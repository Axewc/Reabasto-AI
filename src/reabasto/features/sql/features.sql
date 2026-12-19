-- Feature table for the horizon-demand model. BigQuery Standard SQL, one statement.
--
-- One row per (store_nbr, item_nbr, date = t). The forecast origin is the END of day t:
-- day t's sales are known, the order covers days t+1 .. t+H (see reabasto.domain).
--
-- Source tables (unqualified names; the engine maps them to Parquet/CSV in DuckDB or to
-- `project.dataset.name` in BigQuery):
--   sales_daily      clean/sales.parquet: dense per series from its first sale (no gaps)
--   items            clean/items.parquet
--   stores           clean/stores.parquet
--   holidays_events  csv/holidays_events.csv
--   horizons         (perishable, horizon_days), injected at render time from
--                    config/assumptions.yaml (H = L + R), so H lives in one place only.
--
-- History features use sales up to and including t (rows-based windows are exact because
-- the clean table is dense per series):
--   lag_k   unit_sales on day t+1-k: the same weekday as the first horizon day, k days
--           earlier (lag_7 = t-6, lag_14 = t-13, lag_28 = t-27). NULL before the series starts.
--   ma_7    mean of unit_sales over t-6 .. t   (NULL unless all 7 days exist)
--   ma_28   mean of unit_sales over t-27 .. t  (NULL unless all 28 days exist)
--   std_28  sample std over t-27 .. t          (NULL unless all 28 days exist)
--   dow     day of week of t, BigQuery semantics 1 = Sunday .. 7 = Saturday
-- Horizon features count days in t+1 .. t+H (known in advance, not sales):
--   promo_days_h    days the item is on promotion (from onpromotion; days past the data
--                   end count as no promotion)
--   holiday_days_h  days off for the store: national, regional (state) or local (city)
--                   holidays, Transfer/Bridge/Additional days; rows with transferred = TRUE
--                   are normal days; Work Day and Event are not days off
--   payday_days_h   days that are the 15th or the last day of the month (quincena)
--   earthquake      1 when t is in 2016-04-16 .. 2016-05-15 (Ecuador earthquake aftermath)
-- Target:
--   y_h     sum of unit_sales over t+1 .. t+H; NULL unless all H days are in the data.

WITH
base AS (
  SELECT
    s.date,
    s.store_nbr,
    s.item_nbr,
    s.unit_sales,
    i.family,
    i.perishable,
    h.horizon_days
  FROM sales_daily AS s
  JOIN items AS i ON i.item_nbr = s.item_nbr
  JOIN horizons AS h ON h.perishable = i.perishable
),

history AS (
  SELECT
    date,
    store_nbr,
    item_nbr,
    family,
    perishable,
    horizon_days,
    LAG(unit_sales, 6) OVER w_series AS lag_7,
    LAG(unit_sales, 13) OVER w_series AS lag_14,
    LAG(unit_sales, 27) OVER w_series AS lag_28,
    IF(COUNT(*) OVER w_7 = 7, AVG(unit_sales) OVER w_7, NULL) AS ma_7,
    IF(COUNT(*) OVER w_28 = 28, AVG(unit_sales) OVER w_28, NULL) AS ma_28,
    IF(COUNT(*) OVER w_28 = 28, STDDEV_SAMP(unit_sales) OVER w_28, NULL) AS std_28
  FROM base
  WINDOW
    w_series AS (PARTITION BY store_nbr, item_nbr ORDER BY date),
    w_7 AS (
      PARTITION BY store_nbr, item_nbr ORDER BY date
      ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ),
    w_28 AS (
      PARTITION BY store_nbr, item_nbr ORDER BY date
      ROWS BETWEEN 27 PRECEDING AND CURRENT ROW
    )
),

store_days_off AS (
  SELECT DISTINCT
    st.store_nbr,
    hol.date
  FROM holidays_events AS hol
  JOIN stores AS st
    ON hol.locale = 'National'
    OR (hol.locale = 'Regional' AND hol.locale_name = st.state)
    OR (hol.locale = 'Local' AND hol.locale_name = st.city)
  WHERE hol.type IN ('Holiday', 'Transfer', 'Additional', 'Bridge')
    AND NOT hol.transferred
),

offsets AS (
  SELECT k
  FROM UNNEST(GENERATE_ARRAY(1, (SELECT MAX(horizon_days) FROM horizons))) AS k
),

window_days AS (
  SELECT
    h.store_nbr,
    h.item_nbr,
    h.date,
    DATE_ADD(h.date, INTERVAL o.k DAY) AS day
  FROM history AS h
  JOIN offsets AS o ON o.k <= h.horizon_days
),

future AS (
  SELECT
    wd.store_nbr,
    wd.item_nbr,
    wd.date,
    COUNT(s.date) AS observed_days,
    SUM(s.unit_sales) AS future_units,
    CAST(COUNTIF(COALESCE(s.onpromotion, FALSE)) AS INT64) AS promo_days_h,
    CAST(COUNTIF(off.date IS NOT NULL) AS INT64) AS holiday_days_h,
    CAST(
      COUNTIF(EXTRACT(DAY FROM wd.day) = 15 OR wd.day = LAST_DAY(wd.day)) AS INT64
    ) AS payday_days_h
  FROM window_days AS wd
  LEFT JOIN sales_daily AS s
    ON s.store_nbr = wd.store_nbr
    AND s.item_nbr = wd.item_nbr
    AND s.date = wd.day
  LEFT JOIN store_days_off AS off
    ON off.store_nbr = wd.store_nbr
    AND off.date = wd.day
  GROUP BY wd.store_nbr, wd.item_nbr, wd.date
)

SELECT
  h.date,
  h.store_nbr,
  h.item_nbr,
  h.family,
  h.lag_7,
  h.lag_14,
  h.lag_28,
  h.ma_7,
  h.ma_28,
  h.std_28,
  EXTRACT(DAYOFWEEK FROM h.date) AS dow,
  h.perishable,
  h.horizon_days,
  f.promo_days_h,
  f.holiday_days_h,
  f.payday_days_h,
  IF(h.date BETWEEN DATE '2016-04-16' AND DATE '2016-05-15', 1, 0) AS earthquake,
  IF(f.observed_days = h.horizon_days, f.future_units, NULL) AS y_h
FROM history AS h
JOIN future AS f
  ON f.store_nbr = h.store_nbr
  AND f.item_nbr = h.item_nbr
  AND f.date = h.date

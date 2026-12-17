## ----setup, include = FALSE---------------------------------------------------
run <- requireNamespace("ranger", quietly = TRUE)
knitr::opts_chunk$set(
  collapse = TRUE,
  comment = "#>",
  fig.width = 7,
  fig.height = 5,
  eval = run
)

## ----build--------------------------------------------------------------------
library(e2tree)

data(panel_health)
head(panel_health)

# intraclass correlation of the outcome (share of between variance)
mu  <- tapply(panel_health$life_expectancy, panel_health$country, mean)
icc <- var(mu[as.character(panel_health$country)]) / var(panel_health$life_expectancy)
round(icc, 2)

## ----fit----------------------------------------------------------------------
m <- panel_e2tree(
  life_expectancy ~ gdp_pc + health_exp + schooling +
    immunization + sanitation + undernourish,
  data = panel_health, unit = "country", time = "year",
  engine = "ranger", ntree = 400, seed = 7)
print(m)

## ----summary------------------------------------------------------------------
summary(m)

## ----plot-between, fig.height = 4.5-------------------------------------------
plot(m, component = "between")

## ----plot-within, fig.height = 4.5--------------------------------------------
plot(m, component = "within")

## ----necessity----------------------------------------------------------------
f <- life_expectancy ~ gdp_pc + health_exp + schooling +
  immunization + sanitation + undernourish

ens_pool  <- ranger::ranger(f, data = panel_health,
                            num.trees = 400, importance = "permutation")
D_pool    <- createDisMatrix(ens_pool, data = panel_health, label = "life_expectancy",
                             parallel = list(active = FALSE, no_cores = 1))
tree_pool <- e2tree(f, panel_health, D_pool, ens_pool,
                    setting = list(impTotal = 0.1, maxDec = 1e-6, n = 2, level = 5))

pooled_fit      <- as.numeric(predict(tree_pool, newdata = panel_health)$fit)
pooled_fidelity <- cor(pooled_fit, panel_health$life_expectancy)^2

c(pooled = pooled_fidelity, decomposed_panel = m$fidelity_panel)

## ----predict------------------------------------------------------------------
newrows <- panel_health[c(1, 17, 33), ]   # one row from each of three countries
predict(m, newdata = newrows)


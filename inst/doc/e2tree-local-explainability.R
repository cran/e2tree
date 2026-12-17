## ----setup, include = FALSE---------------------------------------------------
run <- requireNamespace("randomForest", quietly = TRUE)
knitr::opts_chunk$set(
  collapse = TRUE,
  comment = "#>",
  fig.width = 7,
  fig.height = 5,
  eval = run
)

## ----build--------------------------------------------------------------------
library(e2tree)
library(randomForest)

set.seed(42)
data(iris)

ensemble <- randomForest(Species ~ ., data = iris,
                         importance = TRUE, proximity = TRUE)
D <- createDisMatrix(ensemble, data = iris, label = "Species",
                     parallel = list(active = FALSE, no_cores = 1))
setting <- list(impTotal = 0.1, maxDec = 0.01, n = 2, level = 5)
tree <- e2tree(Species ~ ., iris, D, ensemble, setting)

## ----localloi-----------------------------------------------------------------
# proximities on the scale on which the nLoI is defined (the default)
vs   <- eValidation(iris, tree, D, graph = FALSE)
prox <- proximity(vs)

ll <- localLoI(prox$ensemble, prox$e2tree, fit = tree)
print(ll)

## ----localloi-check-----------------------------------------------------------
# exact decomposition of the published global index
all.equal(mean(ll$obs$loi), loi(prox$ensemble, prox$e2tree)$nloi)

## ----localloi-plot, fig.height = 4--------------------------------------------
plot(ll)

## ----econtribution------------------------------------------------------------
ec <- eContribution(tree, newdata = iris[c(1, 84, 120), ])
print(ec)

## ----econtribution-additive---------------------------------------------------
# baseline + contributions reconstructs the prediction exactly
all.equal(as.numeric(ec$baseline + rowSums(ec$contributions)), ec$prediction)

## ----econtribution-plot, fig.height = 4---------------------------------------
plot(ec, obs = 2)

## ----eneighbors---------------------------------------------------------------
nb <- eNeighbors(tree, ensemble, query = iris[c(1, 84, 120), ], k = 5)
print(nb)

## ----eheterogeneity-----------------------------------------------------------
h <- eHeterogeneity(tree, alpha = 0.1)
print(h)

## ----nodestats----------------------------------------------------------------
term <- nodes(tree, terminal = TRUE)$node
ns <- nodeStats(tree, node = term[1])
print(ns)
plot(ns)

## ----nodecompare, fig.height = 4----------------------------------------------
cmp <- plotNodeComparison(tree, term[1], term[2])
head(cmp)

## ----together-----------------------------------------------------------------
ec2 <- eContribution(tree, newdata = iris[c(1, 84, 120), ], reliability = ll)
ec2$reliability

## ----regression---------------------------------------------------------------
data(mtcars)
set.seed(7)
tr <- sample(nrow(mtcars), 24)

ens_r  <- randomForest(mpg ~ ., data = mtcars[tr, ], ntree = 400,
                       proximity = TRUE)
D_r    <- createDisMatrix(ens_r, data = mtcars[tr, ], label = "mpg",
                          parallel = list(active = FALSE, no_cores = 1))
tree_r <- e2tree(mpg ~ ., mtcars[tr, ], D_r, ens_r,
                 list(impTotal = 0.1, maxDec = 1e-6, n = 2, level = 5))

ec_r <- eContribution(tree_r, newdata = mtcars[tr[1:3], ])
print(ec_r)

## ----explain------------------------------------------------------------------
ex <- explain(tree, ensemble, newdata = iris[c(1, 84, 120), ],
              reliability = ll, counterfactual = TRUE, stability = TRUE,
              B = 50, seed = 1)
print(ex)

## ----counterfactual-----------------------------------------------------------
cf <- eCounterfactual(tree, newdata = iris[c(84, 120), ], ensemble = ensemble)
print(cf)

## ----stability----------------------------------------------------------------
st <- eStability(tree, ensemble, newdata = iris[c(1, 84, 120), ],
                 B = 100, seed = 1)
print(st)


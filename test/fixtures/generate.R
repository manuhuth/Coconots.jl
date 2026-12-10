# Generator of the reference values of the generic order 1-4 model (test/fixtures/generic_fixtures.jl).
# Needs the R package coconots (version with the generic higher-order models, i.e. the one that has
# ho_new/ho_eval/ho_assess/ho_density); run from the repository root: Rscript test/fixtures/generate.R
suppressMessages(library(coconots))
ns <- asNamespace("coconots")
ho_new <- get("ho_new", ns); ho_eval <- get("ho_eval", ns); ho_assess <- get("ho_assess", ns)
ho_density <- get("ho_density", ns); ho_rates <- get("ho_rates", ns); ho_lagsets <- get("ho_lagsets", ns)
check_par <- get("coco_ho_check_par", ns); par_names <- get("coco_ho_par_names", ns)
sim_ho <- get("cocoSim_ho", ns)
set.seed(20261210)

num <- function(x) ifelse(x == round(x) & abs(x) < 1e15, sprintf("%.1f", x), sprintf("%.17g", x))
vec <- function(x) paste0("[", paste(num(x), collapse = ", "), "]")
ivec <- function(x) paste0("[", paste(as.integer(x), collapse = ", "), "]")
mat <- function(m) paste0("[", paste(apply(m, 1, function(r) paste(num(r), collapse = " ")), collapse = "; "), "]")
str <- function(x) paste0("\"", x, "\"")
bool <- function(x) if (x) "true" else "false"

# alpha points (lag sets by size, then lexicographically): interior, boundary (zeros), near unit root
alpha_pts <- list(
  "1" = list(interior = 0.4, boundary = 0, unitroot = 1 - 1e-5),
  "2" = list(interior = c(0.2, 0.1, 0.15), boundary = c(0, 0.2, 0), unitroot = c(0.3, 0.3, 0.4 - 1e-5)),
  "3" = list(interior = c(0.1, 0.05, 0.05, 0.04, 0.04, 0.03, 0.02), boundary = c(0.2, 0, 0.1, 0, 0, 0, 0.05),
             unitroot = c(rep(0, 6), 1 - 1e-5)),
  "4" = list(interior = c(0.1, 0.05, 0.05, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01),
             boundary = c(0.3, 0, 0.1, 0, 0, 0, 0, 0.05, 0, 0, 0, 0, 0, 0, 0),
             unitroot = c(rep(0, 14), 1 - 1e-5))
)
lam_pts <- c(interior = 1, boundary = 0.8, unitroot = 2e-5)
eta_pts <- c(interior = 0.2, boundary = 0, unitroot = 0.1)
for (p in 1:4) for (nm in names(lam_pts)) {   # all points must be admissible
  a <- alpha_pts[[as.character(p)]][[nm]]
  check_par(a, eta_pts[[nm]], TRUE, p, lam_pts[[nm]])
}

series <- function(p, gp, n) {
  a <- alpha_pts[[as.character(p)]]$interior
  as.integer(sim_ho(if (gp) "GP" else "Poisson", p, c(1, a, if (gp) 0.2), n))
}

out <- character()
emit <- function(...) out <<- c(out, paste0(...))

# ---- lag sets, rates (lambda = 1) of the interior points
emit("const FIX_LAGSETS = [", paste(vapply(1:4, function(p) ivec(ho_lagsets(p)), ""), collapse = ", "), "]")
emit("const FIX_RATES = [")
for (p in 1:4) {
  a <- alpha_pts[[as.character(p)]]
  for (nm in names(a)) emit("    (p = ", p, ", point = ", str(nm), ", alpha = ", vec(a[[nm]]), ", rates = ", vec(ho_rates(a[[nm]], p, TRUE)), "),")
}
emit("]")
emit("const FIX_NAMES = [")
for (p in 1:4) for (gp in c(FALSE, TRUE))
  emit("    (p = ", p, ", gp = ", bool(gp), ", names = [", paste(str(par_names(p, gp)), collapse = ", "), "]),")
emit("]")

# ---- negative log-likelihood, gradient, Hessian (natural parameters; mean = TRUE: mu in place of lambda)
emit("const FIX_NLL = [")
nll_fix <- function(name, p, gp, q, link = "log", X = NULL, y, mean = FALSE) {
  prob <- ho_new(as.integer(y), p)
  r <- ho_eval(prob, q, TRUE, gp, X, link, "hessian", 1L, FALSE, mean)
  emit("    (name = ", str(name), ", p = ", p, ", gp = ", bool(gp), ", mean = ", bool(mean), ", link = ", str(link),
       ", data = ", ivec(y), ", xreg = ", if (is.null(X)) "nothing" else mat(X), ", q = ", vec(q),
       ", value = ", num(r$value), ", grad = ", vec(r$gradient), ", hess = ", mat(r$hessian), "),")
}
for (p in 1:4) {
  n <- if (p == 4) 60 else 80
  for (gp in c(FALSE, TRUE)) {
    y <- series(p, gp, n)
    for (nm in names(lam_pts)) {
      a <- alpha_pts[[as.character(p)]][[nm]]
      q <- c(lam_pts[[nm]], a, if (gp) eta_pts[[nm]])
      nll_fix(paste0("nocov-", nm, "-p", p, if (gp) "-GP" else "-Poisson"), p, gp, q, y = y)
    }
    if (p %in% 2:3) {   # stationary-mean coordinates (mu = lambda / (1 - sum(alpha))) at the near unit root point
      a <- alpha_pts[[as.character(p)]]$unitroot
      nll_fix(paste0("nocov-mean-unitroot-p", p, if (gp) "-GP" else "-Poisson"), p, gp, c(2, a, if (gp) 0.1), y = y, mean = TRUE)
      a <- alpha_pts[[as.character(p)]]$interior
      nll_fix(paste0("nocov-mean-interior-p", p, if (gp) "-GP" else "-Poisson"), p, gp, c(2, a, if (gp) 0.2), y = y, mean = TRUE)
    }
  }
}
betas <- list(log = c(0.2, 0.3), identity = c(0.8, 0.7), relu = c(0.6, 0.9), softplus = c(0.3, 0.5))
for (p in 1:3) for (link in names(betas)) for (gp in c(FALSE, TRUE)) {
  n <- 40
  y <- series(p, gp, n)
  X <- cbind(1, round(runif(n), 3))
  for (nm in c("interior", "boundary")) {
    a <- alpha_pts[[as.character(p)]][[nm]]
    q <- c(a, if (gp) eta_pts[[nm]], betas[[link]])
    nll_fix(paste0("cov-", nm, "-", link, "-p", p, if (gp) "-GP" else "-Poisson"), p, gp, q, link, X, y)
  }
}
{   # order 4 with covariates, and the mean coordinates with covariates (identity, relu: positively homogeneous)
  n <- 30; y <- series(4, TRUE, n); X <- cbind(1, round(runif(n), 3))
  nll_fix("cov-interior-log-p4-GP", 4, TRUE, c(alpha_pts[["4"]]$interior, 0.2, betas$log), "log", X, y)
  nll_fix("cov-interior-identity-p4-Poisson", 4, FALSE, c(alpha_pts[["4"]]$interior, betas$identity), "identity", X, y)
  n <- 40; y <- series(2, TRUE, n); X <- cbind(1, round(runif(n), 3))
  nll_fix("cov-mean-identity-p2-GP", 2, TRUE, c(alpha_pts[["2"]]$interior, 0.2, betas$identity), "identity", X, y, mean = TRUE)
  nll_fix("cov-mean-relu-p2-Poisson", 2, FALSE, c(alpha_pts[["2"]]$unitroot, betas$relu), "relu", X, y, mean = TRUE)
}
emit("]")

# ---- one-step pmf (ho_density) on 0..15 for all points
emit("const FIX_PMF = [")
hists <- list(c(2, 0, 1, 3), c(0, 0, 0, 0), c(3, 1, 4, 2))
for (p in 1:4) for (gp in c(FALSE, TRUE)) for (nm in names(lam_pts)) for (h in hists) {
  a <- alpha_pts[[as.character(p)]][[nm]]
  eta <- if (gp) eta_pts[[nm]] else 0
  ok <- check_par(a, eta, TRUE, p, lam_pts[[nm]])
  th <- pmax(lam_pts[[nm]] * ho_rates(ok$alpha, p, TRUE), 0)
  hh <- as.integer(h[seq_len(p)])
  pm <- ho_density(p, th, ok$eta, gp && eta != 0 || gp, hh, 15L)
  emit("    (p = ", p, ", gp = ", bool(gp), ", point = ", str(nm), ", lambda = ", num(lam_pts[[nm]]), ", alpha = ", vec(a),
       ", eta = ", num(eta), ", hist = ", ivec(hh), ", pmf = ", vec(pm), "),")
}
emit("]")

# ---- assessment: p(x_t), sum p^2, RPS, F(x_t - 1), F(x_t), conditional mean and variance
emit("const FIX_ASSESS = [")
for (p in 1:4) for (gp in c(FALSE, TRUE)) {
  n <- if (p == 4) 40 else 60
  y <- series(p, gp, n)
  a <- alpha_pts[[as.character(p)]]$interior
  eta <- if (gp) 0.2 else 0
  r <- ho_assess(p, gp, 1, a, eta, y, 0L, 1e-10, TRUE, 1L)
  emit("    (p = ", p, ", gp = ", bool(gp), ", lambda = [1.0], alpha = ", vec(a), ", eta = ", num(eta), ", data = ", ivec(y), ", res = ", mat(r), "),")
}
{   # covariates (time-varying lambda)
  n <- 40; p <- 2; y <- series(p, TRUE, n)
  lam <- round(runif(n - p, 0.5, 1.5), 3)
  a <- alpha_pts[["2"]]$interior
  r <- ho_assess(p, TRUE, lam, a, 0.2, y, 0L, 1e-10, TRUE, 1L)
  emit("    (p = ", p, ", gp = true, lambda = ", vec(lam), ", alpha = ", vec(a), ", eta = 0.2, data = ", ivec(y), ", res = ", mat(r), "),")
}
emit("]")

writeLines(c("# Generated by test/fixtures/generate.R (reference values of the generic order 1-4 model). Do not edit.", out),
           "test/fixtures/generic_fixtures.jl")

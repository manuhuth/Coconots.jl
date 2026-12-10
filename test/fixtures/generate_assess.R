# Generator of the reference values of the assessment functions (test/fixtures/assess_fixtures.jl): cocoScore, cocoPit,
# cocoResid, dGP, pGP and the one-step forecast of the R package coconots (version with the generic higher-order
# models) on hand-made generic fit objects. Run from the repository root: Rscript test/fixtures/generate_assess.R
suppressMessages(library(coconots))
ns <- asNamespace("coconots")
sim_ho <- get("cocoSim_ho", ns); one_step <- get("cocoForecastOneStep", ns)
set.seed(20261211)
num <- function(x) ifelse(x == round(x) & abs(x) < 1e15, sprintf("%.1f", x), sprintf("%.17g", x))
vec <- function(x) paste0("[", paste(num(x), collapse = ", "), "]")
ivec <- function(x) paste0("[", paste(as.integer(x), collapse = ", "), "]")
mat <- function(m) paste0("[", paste(apply(m, 1, function(r) paste(num(r), collapse = " ")), collapse = "; "), "]")
str <- function(x) paste0("\"", x, "\"")
bool <- function(x) if (x) "true" else "false"
out <- character(0)
emit <- function(...) out <<- c(out, paste0(...))

alpha_int <- list("1" = 0.4, "2" = c(0.2, 0.1, 0.15), "3" = c(0.1, 0.05, 0.05, 0.04, 0.04, 0.03, 0.02),
                  "4" = c(0.1, 0.05, 0.05, 0.05, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01))
# name, order, GP, link (NULL: no covariates), n, alpha, eta, beta (covariates) or lambda
cases <- list()
for (p in 1:4) for (gp in c(FALSE, TRUE))
  cases[[length(cases) + 1]] <- list(name = paste0("nocov-p", p, if (gp) "-GP" else "-Poisson"), p = p, gp = gp, link = NULL,
                                     n = if (p == 4) 40 else 60, alpha = alpha_int[[as.character(p)]], eta = if (gp) 0.2 else NULL, beta = 1)
cases[[length(cases) + 1]] <- list(name = "cov-p1-GP-log", p = 1, gp = TRUE, link = "log", n = 50, alpha = 0.4, eta = 0.2, beta = c(0.1, 0.2))
cases[[length(cases) + 1]] <- list(name = "cov-p2-GP-log", p = 2, gp = TRUE, link = "log", n = 50, alpha = alpha_int[["2"]], eta = 0.2, beta = c(0.1, 0.2))
cases[[length(cases) + 1]] <- list(name = "cov-p2-Poisson-identity", p = 2, gp = FALSE, link = "identity", n = 50, alpha = alpha_int[["2"]], eta = NULL, beta = c(0.8, 0.7))
cases[[length(cases) + 1]] <- list(name = "cov-p3-Poisson-softplus", p = 3, gp = FALSE, link = "softplus", n = 40, alpha = alpha_int[["3"]], eta = NULL, beta = c(0.3, 0.5))
cases[[length(cases) + 1]] <- list(name = "cov-p4-GP-log", p = 4, gp = TRUE, link = "log", n = 30, alpha = alpha_int[["4"]], eta = 0.2, beta = c(0.1, 0.2))
# heavy tail (support doubling of the one-step forecast, growth of the summation range)
cases[[length(cases) + 1]] <- list(name = "tail-p1-GP", p = 1, gp = TRUE, link = NULL, n = 60, alpha = 0.5, eta = 0.7, beta = 2)
cases[[length(cases) + 1]] <- list(name = "tail-p2-GP", p = 2, gp = TRUE, link = NULL, n = 60, alpha = c(0.3, 0.2, 0.1), eta = 0.6, beta = 1.5)

emit("const FIX_ASSESS_R = [")
for (cs in cases) {
  p <- cs$p; gp <- cs$gp; cov <- !is.null(cs$link); n <- cs$n
  if (cov) {
    X <- cbind(1, round(runif(n), 3))
    lam <- get("applyLinkFunctionVec", ns)(X %*% cs$beta, cs$link)
    ts <- as.integer(sim_ho(if (gp) "GP" else "Poisson", p, c(cs$alpha, cs$eta, cs$beta), n, X, as.integer(rep(1, p)), cs$link))
    par <- c(cs$alpha, cs$eta, cs$beta)
  } else {
    X <- NULL
    par <- c(cs$beta, cs$alpha, cs$eta)
    ts <- as.integer(sim_ho(if (gp) "GP" else "Poisson", p, par, n))
  }
  coco <- list(par = par, ts = ts, type = if (gp) "GP" else "Poisson", order = p, cov = X, link_function = cs$link %||% "log",
               likelihood = -100, legacy = FALSE, julia_reg = NULL)
  sc50 <- cocoScore(coco, max_x = 50); sc5 <- cocoScore(coco, max_x = 5)
  pit <- cocoPit(coco, J = 10); pit5 <- cocoPit(coco, J = 4, conf.alpha = 0.1)
  rs <- cocoResid(coco)
  emit("    (name = ", str(cs$name), ", p = ", p, ", gp = ", bool(gp), ", link = ", str(coco$link_function), ", data = ", ivec(ts),
       ", xreg = ", if (is.null(X)) "nothing" else mat(X), ", par = ", vec(par), ",")
  emit("     score50 = ", vec(unlist(sc50)), ", score5 = ", vec(unlist(sc5)), ",")
  emit("     pit10 = ", vec(pit[["PIT values"]]), ", pit10_p = ", num(pit$p_value), ", pit10_band = ", vec(pit$confidence_bands), ", pit10_J = ", pit$J, ",")
  emit("     pit4 = ", vec(pit5[["PIT values"]]), ", pit4_p = ", num(pit5$p_value), ", pit4_band = ", vec(pit5$confidence_bands), ", pit4_J = ", pit5$J, ",")
  emit("     fitted = ", vec(rs$fitted), ", resid = ", vec(rs$residuals), ", pearson = ", vec(rs$pe.resid), ", condvar = ", vec(rs$cond.var), ",")
  xcast <- if (cov) c(1, 0.4) else NULL
  fc <- one_step(coco, xcast = xcast)[[1]]
  fcm <- one_step(coco, max = 20, xcast = xcast, alpha = 0.1)[[1]]
  emit("     xcast = ", if (cov) vec(xcast) else "nothing", ", fc_density = ", vec(fc$density), ", fc_mode = ", num(fc$mode), ", fc_mean = ", num(fc$mean),
       ", fc_median = ", num(fc$median), ", fc_lower = ", num(fc$lower), ", fc_upper = ", num(fc$upper), ",")
  emit("     fcm_density = ", vec(fcm$density), ", fcm_mode = ", num(fcm$mode), ", fcm_mean = ", num(fcm$mean), ", fcm_median = ", num(fcm$median),
       ", fcm_lower = ", num(fcm$lower), ", fcm_upper = ", num(fcm$upper), "),")
}
emit("]")

emit("const FIX_DGP = [")
for (p in 1:4) for (gp in c(FALSE, TRUE)) {
  a <- alpha_int[[as.character(p)]]; par <- c(1.3, a, if (gp) 0.25)
  past <- as.integer(c(2, 0, 3, 1)[seq_len(p)])
  emit("    (p = ", p, ", par = ", vec(par), ", past = ", ivec(past), ", d = ", vec(dGP(0:12, past, par)), ", cdf = ", vec(pGP(0:12, past, par)),
       ", dneg = ", vec(dGP(c(-1, 3, 3, 0), past, par)), ", pbig = ", num(pGP(100, past, par)), "),")
}
emit("]")
writeLines(c("# Generated by test/fixtures/generate_assess.R (assessment functions of the R package). Do not edit.", out),
           "test/fixtures/assess_fixtures.jl")

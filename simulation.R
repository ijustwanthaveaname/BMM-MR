################################################################################
# 贝叶斯混合模型(BMM) vs 其他MR方法的综合模拟评估脚本 - 完全修正版
# 基于cmdstanr实现，考虑6种SNP混合成分
################################################################################

# ==================== 加载必要的包 ====================
library(MendelianRandomization)
library(MRPRESSO)
library(MR.CUE)
library(MRMix)
library(mr.raps)
library(tidyverse)
library(parallel)
library(ggplot2)
library(gridExtra)
library(patchwork)
library(mvtnorm)
library(pbapply)

if (!require(pbapply, quietly = TRUE)) {
  message("Package 'pbapply' not installed. Progress bars will be disabled.")
  pbapply_available <- FALSE
} else {
  pbapply_available <- TRUE
}

# 加载你的BMM模型脚本
Sys.setenv(TBB_CXX_TYPE = "gcc")
source("/home/yww/MR-MixBayes2/hbmr43comp_cmdstanr.R")
source("/home/yww/MR-MixBayes2/Scenario_specific_plots.R")

# 编译模型
compiled_models <- compile_stan_models()

# ==================== 模拟数据生成函数 ====================

generate_simulation_data <- function(
    J = 1000,
    theta_true = 0.2,
    delta_true = 0,
    prop_valid = 0.3,
    prop_valid_uhp = 0.2,
    prop_chp = 0.1,
    prop_chp_uhp = 0.2,
    prop_uhp = 0.1,
    prop_null = 0.1,
    sigma_x = 0.1,
    sigma_uhp = 0.05,
    sigma_chp_specific = 0.02,
    n_x = 50000,
    n_y = 50000,
    rho_e = 0) {
  
  stopifnot(
    J > 0, n_x > 0, n_y > 0,
    abs(rho_e) <= 1,
    sigma_x > 0, sigma_uhp >= 0, sigma_chp_specific >= 0
  )
  
  total_prop <- prop_valid + prop_valid_uhp + prop_chp + 
                prop_chp_uhp + prop_uhp + prop_null
  if (abs(total_prop - 1) > 1e-6) {
    stop(sprintf("SNP proportions must sum to 1.0, got %.6f\n", total_prop))
  }
  
  n_valid <- round(J * prop_valid)
  n_valid_uhp <- round(J * prop_valid_uhp)
  n_chp <- round(J * prop_chp)
  n_chp_uhp <- round(J * prop_chp_uhp)
  n_uhp <- round(J * prop_uhp)
  n_null <- J - (n_valid + n_valid_uhp + n_chp + n_chp_uhp + n_uhp)
  
  if (n_null < 0) {
    stop(sprintf("Negative n_null (%d). Check proportions.", n_null))
  }
  
  snp_types <- sample(c(
    rep("valid", n_valid),
    rep("valid_uhp", n_valid_uhp),
    rep("chp", n_chp),
    rep("chp_uhp", n_chp_uhp),
    rep("uhp", n_uhp),
    rep("null", n_null)
  ))
  
  beta_x_true <- numeric(J)
  beta_y_true <- numeric(J)
  
  for (i in 1:J) {
    type <- snp_types[i]
    
    if (type == "valid") {
      gamma <- rnorm(1, 0, sigma_x)
      beta_x_true[i] <- gamma
      beta_y_true[i] <- theta_true * gamma
      
    } else if (type == "valid_uhp") {
      gamma <- rnorm(1, 0, sigma_x)
      uy <- rnorm(1, 0, sigma_uhp)
      beta_x_true[i] <- gamma
      beta_y_true[i] <- theta_true * gamma + uy
      
    } else if (type == "chp") {
      gamma <- rnorm(1, 0, sigma_x)
      alpha_shared <- delta_true * gamma
      alpha_specific <- rnorm(1, 0, sigma_chp_specific)
      beta_x_true[i] <- gamma
      beta_y_true[i] <- theta_true * gamma + alpha_shared + alpha_specific
      
    } else if (type == "chp_uhp") {
      gamma <- rnorm(1, 0, sigma_x)
      alpha_shared <- delta_true * gamma
      alpha_specific <- rnorm(1, 0, sigma_chp_specific)
      uy <- rnorm(1, 0, sigma_uhp)
      beta_x_true[i] <- gamma
      beta_y_true[i] <- theta_true * gamma + alpha_shared + alpha_specific + uy
      
    } else if (type == "uhp") {
      gamma <- rnorm(1, 0, sigma_x)
      uy <- rnorm(1, 0, sigma_uhp)
      beta_x_true[i] <- gamma
      beta_y_true[i] <- theta_true * gamma + uy
      
    } else if (type == "null") {
      beta_x_true[i] <- 0
      beta_y_true[i] <- 0
    }
  }
  
  se_x <- sqrt(1 / n_x)
  se_y <- sqrt(1 / n_y)
  
  if (abs(rho_e) > 1e-6) {
    Sigma_error <- matrix(
      c(se_x^2, rho_e * se_x * se_y,
        rho_e * se_x * se_y, se_y^2),
      nrow = 2
    )
    errors <- rmvnorm(J, mean = c(0, 0), sigma = Sigma_error)
    beta_X <- beta_x_true + errors[, 1]
    beta_Y <- beta_y_true + errors[, 2]
  } else {
    beta_X <- beta_x_true + rnorm(J, 0, se_x)
    beta_Y <- beta_y_true + rnorm(J, 0, se_y)
  }
  
  se_X <- rep(se_x, J)
  se_Y <- rep(se_y, J)
  z_x <- beta_X / se_X
  p_x <- 2 * pnorm(-abs(z_x))
  
  stopifnot(
    all(se_X > 0), all(se_Y > 0),
    length(beta_X) == J, length(beta_Y) == J,
    length(snp_types) == J
  )
  
  return(list(
    beta_X = beta_X, beta_Y = beta_Y,
    se_X = se_X, se_Y = se_Y, p_x = p_x,
    beta_x_true = beta_x_true, beta_y_true = beta_y_true,
    theta_true = theta_true, delta_true = delta_true,
    snp_types = snp_types, actual_props = table(snp_types) / J,
    n_x = n_x, n_y = n_y, rho_e = rho_e
  ))
}

# ==================== MR方法包装函数 ====================
# [保持原有的run_BMM, run_IVW, run_Egger等函数不变]
# [这部分代码与你提供的相同，这里省略以节省空间]

run_BMM <- function(df, rho_e = 0, compiled_models = NULL) {
  result <- tryCatch({
    run_mr_model_comparison(
      beta_X = df$betaX, beta_Y = df$betaY,
      se_X = df$seX, se_Y = df$seY,
      rho_e = rho_e, n_chains = 1, iter = 1000, warmup = 200,
      significance_level = 0.05, use_parallel = FALSE,
      compiled_models = compiled_models
    )
  }, error = function(e) {
    warning(sprintf("BMM failed: %s", e$message))
    return(NULL)
  })
  
  if (is.null(result) || is.null(result$final_result)) {
    return(list(
      estimate = NA, se = NA, pvalue = NA,
      ci_lower = NA, ci_upper = NA,
      selected_model = NA, elpd_diff = NA,
      delta_estimate = NA, method = "BMM"
    ))
  }
  
  final_res <- result$final_result
  selected_model <- result$selected_model
  
  comp_table <- result$comparison$comparison_table
  elpd_diff <- if (nrow(comp_table) > 1) abs(comp_table[2, "elpd_diff"]) else 0
  
  delta_estimate <- if (selected_model == "4-comp" && !is.null(final_res$delta)) {
    final_res$delta$mean
  } else {
    NA
  }
  
  return(list(
    estimate = final_res$theta$mean,
    se = final_res$theta$se,
    pvalue = final_res$theta$p_value,
    ci_lower = final_res$theta$ci[1],
    ci_upper = final_res$theta$ci[2],
    selected_model = selected_model,
    elpd_diff = elpd_diff,
    delta_estimate = delta_estimate,
    method = "BMM"
  ))
}

run_IVW <- function(df) {
  result <- tryCatch({
    MRInputObject <- mr_input(bx = df$betaX, bxse = df$seX, 
                               by = df$betaY, byse = df$seY)
    res <- mr_ivw(MRInputObject)
    list(
      estimate = res@Estimate, se = res@StdError, pvalue = res@Pvalue,
      ci_lower = res@CILower, ci_upper = res@CIUpper, method = "IVW"
    )
  }, error = function(e) {
    warning(sprintf("IVW failed: %s", e$message))
    list(estimate = NA, se = NA, pvalue = NA, 
         ci_lower = NA, ci_upper = NA, method = "IVW")
  })
  return(result)
}

run_Egger <- function(df) {
  result <- tryCatch({
    MRInputObject <- mr_input(bx = df$betaX, bxse = df$seX, 
                               by = df$betaY, byse = df$seY)
    res <- mr_egger(MRInputObject)
    list(
      estimate = res@Estimate, se = res@StdError.Est,
      pvalue = res@Pvalue.Est,
      ci_lower = res@CILower.Est, ci_upper = res@CIUpper.Est,
      intercept = res@Intercept, intercept_pvalue = res@Pvalue.Int,
      method = "MR-Egger"
    )
  }, error = function(e) {
    warning(sprintf("MR-Egger failed: %s", e$message))
    list(estimate = NA, se = NA, pvalue = NA,
         ci_lower = NA, ci_upper = NA, method = "MR-Egger")
  })
  return(result)
}

run_WeightedMedian <- function(df) {
  result <- tryCatch({
    MRInputObject <- mr_input(bx = df$betaX, bxse = df$seX, 
                               by = df$betaY, byse = df$seY)
    res <- mr_median(MRInputObject, weighting = "weighted", iterations = 1000)
    list(
      estimate = res@Estimate, se = res@StdError, pvalue = res@Pvalue,
      ci_lower = res@CILower, ci_upper = res@CIUpper,
      method = "Weighted Median"
    )
  }, error = function(e) {
    warning(sprintf("Weighted Median failed: %s", e$message))
    list(estimate = NA, se = NA, pvalue = NA,
         ci_lower = NA, ci_upper = NA, method = "Weighted Median")
  })
  return(result)
}

run_WeightedMode <- function(df) {
  result <- tryCatch({
    MRInputObject <- mr_input(bx = df$betaX, bxse = df$seX, 
                               by = df$betaY, byse = df$seY)
    res <- mr_mbe(MRInputObject, weighting = "weighted", stderror = "delta")
    list(
      estimate = res@Estimate, se = res@StdError, pvalue = res@Pvalue,
      ci_lower = res@CILower, ci_upper = res@CIUpper,
      method = "Weighted Mode"
    )
  }, error = function(e) {
    warning(sprintf("Weighted Mode failed: %s", e$message))
    list(estimate = NA, se = NA, pvalue = NA,
         ci_lower = NA, ci_upper = NA, method = "Weighted Mode")
  })
  return(result)
}

run_MRPRESSO <- function(df) {
  result <- tryCatch({
    presso_res <- mr_presso(
      BetaOutcome = "betaY", BetaExposure = "betaX",
      SdOutcome = "seY", SdExposure = "seX",
      data = df, OUTLIERtest = TRUE, DISTORTIONtest = TRUE,
      NbDistribution = 1000, SignifThreshold = 0.05
    )
    
    global_p <- tryCatch({
      as.numeric(presso_res$`MR-PRESSO results`$`Global Test`$Pvalue)
    }, warning = function(w) NA, error = function(e) NA)
    
    main_res <- presso_res$`Main MR results`
    
    if (!is.na(global_p) && global_p < 0.05 && 
        "Outlier-corrected" %in% main_res$`MR Analysis`) {
      final_row <- main_res[main_res$`MR Analysis` == "Outlier-corrected", ]
    } else {
      final_row <- main_res[main_res$`MR Analysis` == "Raw", ]
    }
    
    list(
      estimate = final_row$`Causal Estimate`, se = final_row$Sd,
      pvalue = final_row$`P-value`,
      ci_lower = final_row$`Causal Estimate` - 1.96 * final_row$Sd,
      ci_upper = final_row$`Causal Estimate` + 1.96 * final_row$Sd,
      method = "MR-PRESSO"
    )
  }, error = function(e) {
    warning(sprintf("MR-PRESSO failed: %s", e$message))
    list(estimate = NA, se = NA, pvalue = NA,
         ci_lower = NA, ci_upper = NA, method = "MR-PRESSO")
  })
  return(result)
}

run_MRCUE <- function(df, rho = 0) {
  result <- tryCatch({
    res <- MR.CUE::MRCUEIndep(df$betaX, df$betaY, df$seX, df$seY, rho = rho)
    list(
      estimate = res$beta.hat, se = res$beta.se,
      pvalue = res$beta.p.value,
      ci_lower = res$beta.hat - 1.96 * res$beta.se,
      ci_upper = res$beta.hat + 1.96 * res$beta.se,
      method = "MR-CUE"
    )
  }, error = function(e) {
    warning(sprintf("MR-CUE failed: %s", e$message))
    list(estimate = NA, se = NA, pvalue = NA,
         ci_lower = NA, ci_upper = NA, method = "MR-CUE")
  })
  return(result)
}

run_MRMix <- function(df) {
  result <- tryCatch({
    res <- MRMix::MRMix(df$betaX, df$betaY, df$seX, df$seY)
    list(
      estimate = res$theta, se = res$SE_theta,
      pvalue = res$pvalue_theta,
      ci_lower = res$theta - 1.96 * res$SE_theta,
      ci_upper = res$theta + 1.96 * res$SE_theta,
      method = "MRMix"
    )
  }, error = function(e) {
    warning(sprintf("MRMix failed: %s", e$message))
    list(estimate = NA, se = NA, pvalue = NA,
         ci_lower = NA, ci_upper = NA, method = "MRMix")
  })
  return(result)
}

run_RAPS <- function(df) {
  result <- tryCatch({
    res <- mr.raps::mr.raps.mle(df$betaX, df$betaY, df$seX, df$seY)
    list(
      estimate = res$beta.hat, se = res$beta.se,
      pvalue = res$beta.p.value,
      ci_lower = res$beta.hat - 1.96 * res$beta.se,
      ci_upper = res$beta.hat + 1.96 * res$beta.se,
      method = "RAPS"
    )
  }, error = function(e) {
    warning(sprintf("RAPS failed: %s", e$message))
    list(estimate = NA, se = NA, pvalue = NA,
         ci_lower = NA, ci_upper = NA, method = "RAPS")
  })
  return(result)
}

# ==================== 运行所有方法 ====================

run_all_methods <- function(sim_data, iv_threshold = 5e-8, min_ivs = 3,
                            rho_e = 0, compiled_models = NULL,
                            verbose = FALSE) {
  z_x <- sim_data$beta_X / sim_data$se_X
  p_x <- 2 * pnorm(-abs(z_x))
  selected <- p_x < iv_threshold
  
  if (sum(selected) < min_ivs) {
    if (verbose) {
      cat(sprintf("  Too few IVs: %d (minimum: %d)\n", sum(selected), min_ivs))
    }
    return(NULL)
  }
  
  df <- data.frame(
    betaX = sim_data$beta_X[selected],
    betaY = sim_data$beta_Y[selected],
    seX = sim_data$se_X[selected],
    seY = sim_data$se_Y[selected]
  )
  
  results <- list()
  
  if (verbose) cat("  Running BMM...\n")
  results$BMM <- run_BMM(df, rho_e = rho_e, compiled_models = compiled_models)
  
  if (verbose) cat("  Running IVW...\n")
  results$IVW <- run_IVW(df)
  
  if (verbose) cat("  Running MR-Egger...\n")
  results$Egger <- run_Egger(df)
  
  if (verbose) cat("  Running Weighted Median...\n")
  results$WeightedMedian <- run_WeightedMedian(df)
  
  if (verbose) cat("  Running Weighted Mode...\n")
  results$WeightedMode <- run_WeightedMode(df)
  
  if (verbose) cat("  Running MR-PRESSO...\n")
  results$MRPRESSO <- run_MRPRESSO(df)
  
  if (verbose) cat("  Running MR-CUE...\n")
  results$MRCUE <- run_MRCUE(df, rho = rho_e)
  
  if (verbose) cat("  Running MRMix...\n")
  results$MRMix <- run_MRMix(df)
  
  if (verbose) cat("  Running RAPS...\n")
  results$RAPS <- run_RAPS(df)
  
  results_df <- do.call(rbind, lapply(names(results), function(name) {
    res <- results[[name]]
    data.frame(
      method = res$method,
      estimate = ifelse(is.null(res$estimate), NA, res$estimate),
      se = ifelse(is.null(res$se), NA, res$se),
      pvalue = ifelse(is.null(res$pvalue), NA, res$pvalue),
      ci_lower = ifelse(is.null(res$ci_lower), NA, res$ci_lower),
      ci_upper = ifelse(is.null(res$ci_upper), NA, res$ci_upper),
      selected_model = ifelse(name == "BMM" && !is.null(res$selected_model), 
                             res$selected_model, NA),
      elpd_diff = ifelse(name == "BMM" && !is.null(res$elpd_diff), 
                        res$elpd_diff, NA),
      delta_estimate = ifelse(name == "BMM" && !is.null(res$delta_estimate),
                             res$delta_estimate, NA),
      stringsAsFactors = FALSE
    )
  }))
  
  return(results_df)
}

# ==================== 场景定义（修正版）====================

define_simulation_scenarios <- function(n_sim = 100) {
  scenarios <- list()
  
  # # 场景1: Baseline
  # param_grid <- expand.grid(
  #   scenario_name = "Baseline",
  #   theta_true = c(0, 0.2, -0.2),
  #   delta_true = 0,
  #   prop_valid = 0.2,
  #   prop_valid_uhp = c(0.3, 0.5),
  #   prop_chp = 0,
  #   prop_chp_uhp = 0,
  #   prop_uhp = 0.1,
  #   n_x = c(50000, 100000),
  #   n_y = 50000,
  #   J = 1000,
  #   rho_e = 0,
  #   stringsAsFactors = FALSE
  # )
  
  # scenarios$baseline <- do.call(rbind, lapply(1:n_sim, function(rep) {
  #   temp <- param_grid
  #   temp$rep_id <- rep
  #   temp
  # }))
  # scenarios$baseline$prop_null <- 1 - (
  #   scenarios$baseline$prop_valid + scenarios$baseline$prop_valid_uhp +
  #   scenarios$baseline$prop_chp + scenarios$baseline$prop_chp_uhp +
  #   scenarios$baseline$prop_uhp
  # )
  
  # 场景2: CHP Bias
  param_grid <- expand.grid(
    scenario_name = "CHP Bias",
    theta_true = c(0, -0.2),
    delta_true = c(-0.6, -0.4, -0.2, 0.2, 0.4, 0.6),
    prop_valid = 0.2,
    prop_valid_uhp = 0.1,
    prop_chp = 0.1,
    prop_chp_uhp = 0.3,
    prop_uhp = 0.1,
    n_x = 100000,
    n_y = 50000,
    J = 1000,
    rho_e = 0,
    stringsAsFactors = FALSE
  )
  
  scenarios$chp_bias <- do.call(rbind, lapply(1:n_sim, function(rep) {
    temp <- param_grid
    temp$rep_id <- rep
    temp
  }))
  scenarios$chp_bias$prop_null <- 1 - (
    scenarios$chp_bias$prop_valid + scenarios$chp_bias$prop_valid_uhp +
    scenarios$chp_bias$prop_chp + scenarios$chp_bias$prop_chp_uhp +
    scenarios$chp_bias$prop_uhp
  )
  scenarios$chp_bias <- scenarios$chp_bias[scenarios$chp_bias$prop_null >= 0, ]
  
  # 场景3: Valid IV Proportion
  param_grid <- expand.grid(
    scenario_name = "Valid IV Proportion",
    theta_true = c(0, -0.2),
    delta_true = 0,
    prop_valid = c(0.1, 0.2, 0.3, 0.4, 0.5),
    prop_valid_uhp = 0.15,
    prop_chp = 0,
    prop_chp_uhp = 0,
    prop_uhp = 0.1,
    n_x = 100000,
    n_y = 50000,
    J = 1000,
    rho_e = 0,
    stringsAsFactors = FALSE
  )
  
  scenarios$valid_iv_proportion <- do.call(rbind, lapply(1:n_sim, function(rep) {
    temp <- param_grid
    temp$rep_id <- rep
    temp
  }))
  scenarios$valid_iv_proportion$prop_null <- 1 - (
    scenarios$valid_iv_proportion$prop_valid +
    scenarios$valid_iv_proportion$prop_valid_uhp +
    scenarios$valid_iv_proportion$prop_chp +
    scenarios$valid_iv_proportion$prop_chp_uhp +
    scenarios$valid_iv_proportion$prop_uhp
  )
  scenarios$valid_iv_proportion <- scenarios$valid_iv_proportion[
    scenarios$valid_iv_proportion$prop_null >= 0, ]
  
  # 场景4: SNP Number
  param_grid <- expand.grid(
    scenario_name = "SNP Number",
    theta_true = c(0, -0.2),
    delta_true = 0,
    prop_valid = 0.3,
    prop_valid_uhp = 0.2,
    prop_chp = 0,
    prop_chp_uhp = 0,
    prop_uhp = 0.1,
    n_x = 100000,
    n_y = 50000,
    J = c(50, 100, 500, 1000),
    rho_e = 0,
    stringsAsFactors = FALSE
  )
  
  scenarios$snp_number <- do.call(rbind, lapply(1:n_sim, function(rep) {
    temp <- param_grid
    temp$rep_id <- rep
    temp
  }))
  scenarios$snp_number$prop_null <- 1 - (
    scenarios$snp_number$prop_valid + scenarios$snp_number$prop_valid_uhp +
    scenarios$snp_number$prop_chp + scenarios$snp_number$prop_chp_uhp +
    scenarios$snp_number$prop_uhp
  )
  
  # 场景5: Sample Overlap
  param_grid <- expand.grid(
    scenario_name = "Sample Overlap",
    theta_true = c(0, -0.2),
    delta_true = 0,
    prop_valid = 0.3,
    prop_valid_uhp = 0.2,
    prop_chp = 0,
    prop_chp_uhp = 0,
    prop_uhp = 0.1,
    n_x = 100000,
    n_y = 100000,
    J = 1000,
    rho_e = c(0, 0.2, 0.4, 0.6),
    stringsAsFactors = FALSE
  )
  
  scenarios$sample_overlap <- do.call(rbind, lapply(1:n_sim, function(rep) {
    temp <- param_grid
    temp$rep_id <- rep
    temp
  }))
  scenarios$sample_overlap$prop_null <- 1 - (
    scenarios$sample_overlap$prop_valid + scenarios$sample_overlap$prop_valid_uhp +
    scenarios$sample_overlap$prop_chp + scenarios$sample_overlap$prop_chp_uhp +
    scenarios$sample_overlap$prop_uhp
  )
  
  # 场景6: Extreme Pleiotropy
  param_grid <- expand.grid(
    scenario_name = "Extreme Pleiotropy",
    theta_true = c(0, -0.2),
    delta_true = c(0.2, 0.3),
    prop_valid = c(0.05, 0.1),
    prop_valid_uhp = 0.05,
    prop_chp = 0.2,
    prop_chp_uhp = 0.4,
    prop_uhp = 0.1,
    n_x = 100000,
    n_y = 50000,
    J = 1000,
    rho_e = 0,
    stringsAsFactors = FALSE
  )
  
  scenarios$extreme_pleiotropy <- do.call(rbind, lapply(1:n_sim, function(rep) {
    temp <- param_grid
    temp$rep_id <- rep
    temp
  }))
  scenarios$extreme_pleiotropy$prop_null <- 1 - (
    scenarios$extreme_pleiotropy$prop_valid +
    scenarios$extreme_pleiotropy$prop_valid_uhp +
    scenarios$extreme_pleiotropy$prop_chp +
    scenarios$extreme_pleiotropy$prop_chp_uhp +
    scenarios$extreme_pleiotropy$prop_uhp
  )
  scenarios$extreme_pleiotropy <- scenarios$extreme_pleiotropy[
    scenarios$extreme_pleiotropy$prop_null >= 0, ]
  
  # 场景7: CHP Proportion
  param_grid <- expand.grid(
    scenario_name = "CHP Proportion",
    theta_true = c(0, -0.2),
    delta_true = 0.3,
    prop_valid = 0.2,
    prop_valid_uhp = 0.1,
    prop_chp = c(0.05, 0.1, 0.15, 0.2),
    prop_chp_uhp = 0.2,
    prop_uhp = 0.1,
    n_x = 100000,
    n_y = 50000,
    J = 1000,
    rho_e = 0,
    stringsAsFactors = FALSE
  )
  
  scenarios$chp_proportion <- do.call(rbind, lapply(1:n_sim, function(rep) {
    temp <- param_grid
    temp$rep_id <- rep
    temp
  }))
  scenarios$chp_proportion$prop_null <- 1 - (
    scenarios$chp_proportion$prop_valid +
    scenarios$chp_proportion$prop_valid_uhp +
    scenarios$chp_proportion$prop_chp +
    scenarios$chp_proportion$prop_chp_uhp +
    scenarios$chp_proportion$prop_uhp
  )
  scenarios$chp_proportion <- scenarios$chp_proportion[
    scenarios$chp_proportion$prop_null >= 0, ]
  
  return(scenarios)
}

# ==================== 运行单次模拟 ====================

run_single_simulation <- function(params, iv_threshold = 5e-8,
                                  min_ivs = 3, compiled_models = NULL) {
  set.seed(params$seed)
  
  sim_data <- generate_simulation_data(
    J = params$J,
    theta_true = params$theta_true,
    delta_true = params$delta_true,
    prop_valid = params$prop_valid,
    prop_valid_uhp = params$prop_valid_uhp,
    prop_chp = params$prop_chp,
    prop_chp_uhp = params$prop_chp_uhp,
    prop_uhp = params$prop_uhp,
    prop_null = params$prop_null,
    n_x = params$n_x,
    n_y = params$n_y,
    rho_e = ifelse(is.null(params$rho_e), 0, params$rho_e)
  )
  
  results <- run_all_methods(
    sim_data, 
    iv_threshold = iv_threshold,
    min_ivs = min_ivs,
    rho_e = ifelse(is.null(params$rho_e), 0, params$rho_e),
    compiled_models = compiled_models,
    verbose = FALSE
  )
  
  if (is.null(results)) {
    return(NULL)
  }
  
  # 添加所有参数信息（关键修改）
  results$sim_id <- params$sim_id
  results$rep_id <- params$rep_id  # 添加重复ID
  results$scenario <- params$scenario_name
  results$theta_true <- params$theta_true
  results$delta_true <- params$delta_true
  results$prop_valid <- params$prop_valid
  results$prop_valid_uhp <- params$prop_valid_uhp  # 重要！
  results$prop_chp <- params$prop_chp
  results$prop_chp_uhp <- params$prop_chp_uhp
  results$prop_uhp <- params$prop_uhp
  results$prop_null <- params$prop_null
  results$n_x <- params$n_x
  results$n_y <- params$n_y
  results$J <- params$J
  results$rho_e <- ifelse(is.null(params$rho_e), 0, params$rho_e)  # 重要！
  
  z_x <- sim_data$beta_X / sim_data$se_X
  p_x <- 2 * pnorm(-abs(z_x))
  results$n_iv <- sum(p_x < iv_threshold)
  
  return(results)
}

# ==================== 并行运行场景 ====================

run_scenario_parallel <- function(scenario_df, n_cores = 4, 
                                  compiled_models = NULL,
                                  use_progress_bar = TRUE) {
  cat(sprintf("场景总行数: %d\n", nrow(scenario_df)))
  
  # 检查是否有rep_id列
  if ("rep_id" %in% names(scenario_df)) {
    n_param_combos <- nrow(unique(scenario_df[, !names(scenario_df) %in% "rep_id"]))
    n_reps <- length(unique(scenario_df$rep_id))
    cat(sprintf("参数组合数: %d, 每组重复次数: %d\n", n_param_combos, n_reps))
  }
  
  scenario_df$sim_id <- 1:nrow(scenario_df)
  scenario_df$seed <- sample.int(1e8, nrow(scenario_df))
  
  param_list <- split(scenario_df, 1:nrow(scenario_df))
  
  cat(sprintf("Running %d simulations on %d cores...\n", 
              nrow(scenario_df), n_cores))
  
  cl <- makeCluster(n_cores)
  cat(sprintf("实际创建的集群worker数量: %d\n", length(cl)))
  on.exit(stopCluster(cl), add = TRUE)
  
  clusterExport(cl, c(
    "run_single_simulation", "generate_simulation_data", "run_all_methods",
    "run_BMM", "run_IVW", "run_Egger", "run_WeightedMedian",
    "run_WeightedMode", "run_MRPRESSO", "run_MRCUE", "run_MRMix", "run_RAPS"
  ), envir = environment())
  
  if (exists("run_mr_model_comparison")) {
    clusterExport(cl, "run_mr_model_comparison", envir = .GlobalEnv)
  }
  
  if (!is.null(compiled_models)) {
    clusterExport(cl, "compiled_models", envir = environment())
  }
  
  clusterEvalQ(cl, {
    library(MendelianRandomization)
    library(MRPRESSO)
    library(MR.CUE)
    library(MRMix)
    library(mr.raps)
    library(mvtnorm)
    library(tidyverse)
    
    if (requireNamespace("cmdstanr", quietly = TRUE)) {
      library(cmdstanr)
    }
    
    source("/home/yww/MR-MixBayes2/hbmr43comp_cmdstanr.R")
    
    if (!exists(".compiled_models")) {
      tryCatch({
        .compiled_models <<- compile_stan_models()
      }, error = function(e) {
        .compiled_models <<- NULL
      })
    }
  })
  
  if (use_progress_bar && pbapply_available) {
    results <- pblapply(param_list, run_single_simulation, 
                       compiled_models = compiled_models, cl = cl)
  } else {
    results <- parLapply(cl, param_list, run_single_simulation, 
                        compiled_models = compiled_models)
  }
  
  results_df <- do.call(rbind, results[!sapply(results, is.null)])
  
  cat(sprintf("Completed: %d/%d simulations successful\n",
              ifelse(nrow(results_df) > 0, nrow(results_df)/9, 0), 
              nrow(scenario_df)))
  
  return(results_df)
}

# ==================== 性能指标计算（关键修正）====================

#' 计算性能指标 - 修正版：包含所有变化的参数
calculate_performance_metrics <- function(results_df, alpha = 0.05) {
  # 首先确定哪些列在数据中实际存在且有变化
  possible_group_vars <- c(
    "scenario", "method", "theta_true", "delta_true",
    "prop_valid", "prop_valid_uhp", "prop_chp", "prop_chp_uhp", 
    "prop_uhp", "prop_null",
    "n_x", "n_y", "J", "rho_e"
  )
  
  # 只保留存在的列
  existing_vars <- possible_group_vars[possible_group_vars %in% names(results_df)]
  
  # 找出真正有变化的列（不同取值超过1个）
  varying_vars <- existing_vars[sapply(existing_vars, function(var) {
    length(unique(results_df[[var]])) > 1
  })]
  
  cat(sprintf("Grouping by these variables: %s\n", 
              paste(varying_vars, collapse = ", ")))
  
  # 使用所有变化的变量进行分组
  metrics <- results_df %>%
    group_by(across(all_of(varying_vars))) %>%
    summarise(
      n_sim = n(),
      mean_estimate = mean(estimate, na.rm = TRUE),
      bias = mean(estimate - theta_true, na.rm = TRUE),
      empirical_se = sd(estimate, na.rm = TRUE),
      mean_reported_se = mean(se, na.rm = TRUE),
      se_ratio = mean_reported_se / empirical_se,
      mse = mean((estimate - theta_true)^2, na.rm = TRUE),
      rmse = sqrt(mse),
      rejection_rate = mean(pvalue < alpha, na.rm = TRUE),
      coverage = mean(
        !is.na(estimate) & !is.na(se) & 
        !is.na(ci_lower) & !is.na(ci_upper) &
        (theta_true >= ci_lower) & (theta_true <= ci_upper), 
        na.rm = TRUE
      ),
      na_rate = sum(is.na(estimate)) / n(),
      mean_n_iv = mean(n_iv, na.rm = TRUE),
      median_estimate = median(estimate, na.rm = TRUE),
      q25_estimate = quantile(estimate, 0.25, na.rm = TRUE),
      q75_estimate = quantile(estimate, 0.75, na.rm = TRUE),
      .groups = "drop"
    )
  
  metrics <- metrics %>%
    mutate(
      metric_type = ifelse(theta_true == 0, "Type I Error", "Power")
    )
  
  cat(sprintf("Total metric rows: %d\n", nrow(metrics)))
  
  return(as.data.frame(metrics))
}

#' 计算BMM模型选择统计 - 修正版
calculate_model_selection_stats <- function(results_df) {
  bmm_results <- results_df %>%
    filter(method == "BMM", !is.na(selected_model))
  
  if (nrow(bmm_results) == 0) {
    message("Note: No BMM results with model selection information found.")
    return(data.frame())
  }
  
  # 找出所有变化的参数
  possible_group_vars <- c(
    "scenario", "theta_true", "delta_true",
    "prop_valid", "prop_valid_uhp", "prop_chp", "prop_chp_uhp",
    "n_x", "n_y", "J", "rho_e"
  )
  
  existing_vars <- possible_group_vars[possible_group_vars %in% names(bmm_results)]
  varying_vars <- existing_vars[sapply(existing_vars, function(var) {
    length(unique(bmm_results[[var]])) > 1
  })]
  
  selection_stats <- bmm_results %>%
    group_by(across(all_of(varying_vars))) %>%
    summarise(
      n_sim = n(),
      prop_3comp = mean(selected_model == "3-comp", na.rm = TRUE),
      prop_4comp = mean(selected_model == "4-comp", na.rm = TRUE),
      mean_elpd_diff = mean(abs(elpd_diff), na.rm = TRUE),
      mean_delta_when_4comp = mean(delta_estimate[selected_model == "4-comp"], 
                                   na.rm = TRUE),
      .groups = "drop"
    )
  
  return(selection_stats)
}

# ==================== 可视化函数（更新）====================

plot_type1_error <- function(metrics, alpha = 0.05) {
  type1_data <- metrics %>%
    filter(metric_type == "Type I Error")
  
  # 创建更详细的标签
  if ("prop_valid_uhp" %in% names(type1_data) && 
      length(unique(type1_data$prop_valid_uhp)) > 1) {
    type1_data <- type1_data %>%
      mutate(
        scenario_label = paste0(
          scenario, "\n",
          "Valid:", round(prop_valid*100), "%, ",
          "Valid+UHP:", round(prop_valid_uhp*100), "%"
        )
      )
  } else {
    type1_data <- type1_data %>%
      mutate(scenario_label = scenario)
  }
  
  p <- ggplot(type1_data, 
              aes(x = method, y = rejection_rate, fill = method)) +
    geom_boxplot(outlier.alpha = 0.3) +
    geom_hline(yintercept = alpha, linetype = "dashed", 
               color = "red", linewidth = 1) +
    facet_wrap(~ scenario_label, scales = "free_x") +
    labs(title = "Type I Error Rate Comparison",
         subtitle = paste0("Nominal level α = ", alpha),
         x = "Method", y = "Rejection Rate") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  return(p)
}

plot_power_curves <- function(metrics) {
  power_data <- metrics %>%
    filter(metric_type == "Power")
  
  # 创建分组标签
  if ("prop_valid_uhp" %in% names(power_data)) {
    power_data <- power_data %>%
      mutate(
        facet_label = paste0(
          "n_x=", n_x/1000, "K",
          if_else(!is.na(prop_valid_uhp), 
                 paste0(", Valid+UHP=", round(prop_valid_uhp*100), "%"),
                 "")
        )
      )
  } else {
    power_data <- power_data %>%
      mutate(facet_label = paste0("n_x=", n_x/1000, "K"))
  }
  
  p <- ggplot(power_data, 
              aes(x = theta_true, y = rejection_rate, 
                  color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    facet_wrap(~ facet_label, scales = "free") +
    labs(title = "Power Comparison Across Methods",
         x = "True Causal Effect (θ)", y = "Power (Rejection Rate)") +
    theme_bw() +
    theme(legend.position = "bottom") +
    scale_color_brewer(palette = "Set1")
  
  return(p)
}

plot_bias_comparison <- function(results_df) {
  bias_data <- results_df %>%
    filter(theta_true != 0) %>%
    mutate(bias = estimate - theta_true)
  
  # 创建标签
  if ("prop_valid_uhp" %in% names(bias_data)) {
    bias_data <- bias_data %>%
      mutate(
        facet_label = paste0(
          "θ=", theta_true, ", δ=", delta_true,
          "\nValid+UHP=", round(prop_valid_uhp*100), "%"
        )
      )
  } else {
    bias_data <- bias_data %>%
      mutate(facet_label = paste0("θ=", theta_true, ", δ=", delta_true))
  }
  
  p <- ggplot(bias_data, 
              aes(x = method, y = bias, fill = method)) +
    geom_boxplot(outlier.alpha = 0.3) +
    geom_hline(yintercept = 0, linetype = "dashed", 
               color = "red", linewidth = 1) +
    facet_wrap(~ facet_label, scales = "free") +
    labs(title = "Bias Comparison Across Methods",
         x = "Method", y = "Bias (Estimate - True θ)") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  return(p)
}

plot_rmse_comparison <- function(metrics) {
  rmse_data <- metrics %>%
    filter(theta_true != 0)
  
  # 确定分面变量
  facet_vars <- c()
  if ("prop_valid" %in% names(rmse_data) && 
      length(unique(rmse_data$prop_valid)) > 1) {
    facet_vars <- c("theta_true", "prop_valid")
  } else if ("n_x" %in% names(rmse_data) && 
             length(unique(rmse_data$n_x)) > 1) {
    facet_vars <- c("theta_true", "n_x")
  } else {
    facet_vars <- "theta_true"
  }
  
  # 创建分面标签
  if (length(facet_vars) > 1) {
    rmse_data <- rmse_data %>%
      mutate(
        facet_label = paste0(
          "θ=", theta_true,
          if_else("prop_valid" %in% facet_vars,
                 paste0(", Valid%=", round(prop_valid*100)),
                 ""),
          if_else("n_x" %in% facet_vars,
                 paste0(", n_x=", n_x/1000, "K"),
                 "")
        )
      )
  } else {
    rmse_data <- rmse_data %>%
      mutate(facet_label = paste0("θ=", theta_true))
  }
  
  p <- ggplot(rmse_data, 
              aes(x = method, y = rmse, fill = method)) +
    geom_bar(stat = "identity", position = "dodge") +
    facet_wrap(~ facet_label, scales = "free") +
    labs(title = "Root Mean Squared Error Comparison",
         x = "Method", y = "RMSE") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  return(p)
}

plot_coverage <- function(metrics) {
  coverage_data <- metrics %>%
    filter(theta_true != 0)
  
  # 创建标签
  if ("delta_true" %in% names(coverage_data)) {
    coverage_data <- coverage_data %>%
      mutate(facet_label = paste0("θ=", theta_true, ", δ=", delta_true))
  } else {
    coverage_data <- coverage_data %>%
      mutate(facet_label = paste0("θ=", theta_true))
  }
  
  p <- ggplot(coverage_data, 
              aes(x = method, y = coverage, fill = method)) +
    geom_bar(stat = "identity") +
    geom_hline(yintercept = 0.95, linetype = "dashed", 
               color = "red", linewidth = 1) +
    facet_wrap(~ facet_label, scales = "free_x") +
    labs(title = "95% CI Coverage Probability",
         x = "Method", y = "Coverage") +
    ylim(0, 1) +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  return(p)
}

plot_model_selection <- function(selection_stats) {
  if (nrow(selection_stats) == 0) {
    message("No model selection statistics to plot.")
    return(NULL)
  }
  
  selection_long <- selection_stats %>%
    pivot_longer(cols = c(prop_3comp, prop_4comp),
                names_to = "model",
                values_to = "proportion") %>%
    mutate(
      model = ifelse(model == "prop_3comp", "3-comp", "4-comp")
    )
  
  # 创建标签
  if ("prop_chp" %in% names(selection_long) && 
      "prop_chp_uhp" %in% names(selection_long)) {
    selection_long <- selection_long %>%
      mutate(
        facet_label = paste0(
          "θ=", theta_true, 
          ", CHP%=", round((prop_chp + prop_chp_uhp)*100)
        )
      )
  } else {
    selection_long <- selection_long %>%
      mutate(facet_label = paste0("θ=", theta_true))
  }
  
  p <- ggplot(selection_long, 
              aes(x = factor(delta_true), y = proportion, fill = model)) +
    geom_bar(stat = "identity", position = "dodge") +
    facet_wrap(~ facet_label, scales = "free") +
    labs(title = "BMM Model Selection Frequencies",
         subtitle = "Which model was selected by ELPD",
         x = "True CHP Bias (δ)", y = "Selection Proportion",
         fill = "Selected Model") +
    theme_bw() +
    scale_fill_brewer(palette = "Pastel1")
  
  return(p)
}

plot_chp_bias_effect <- function(results_df) {
  chp_data <- results_df %>%
    filter(scenario == "CHP Bias", 
           method %in% c("BMM", "IVW", "MR-Egger", "RAPS"))
  
  if (nrow(chp_data) == 0) {
    message("No CHP Bias scenario results to plot.")
    return(NULL)
  }
  
  # 创建标签
  if ("prop_chp" %in% names(chp_data) && 
      "prop_chp_uhp" %in% names(chp_data)) {
    chp_data <- chp_data %>%
      mutate(
        facet_label = paste0(
          "θ=", theta_true, 
          ", CHP%=", round((prop_chp + prop_chp_uhp)*100)
        )
      )
  } else {
    chp_data <- chp_data %>%
      mutate(facet_label = paste0("θ=", theta_true))
  }
  
  p <- ggplot(chp_data, 
              aes(x = delta_true, y = estimate, color = method)) +
    geom_point(alpha = 0.3, position = position_jitter(width = 0.02)) +
    geom_smooth(method = "loess", se = TRUE, linewidth = 1) +
    geom_hline(aes(yintercept = theta_true), 
               linetype = "dashed", color = "red", linewidth = 1) +
    facet_wrap(~ facet_label, scales = "free") +
    labs(title = "Effect Estimates Under CHP Bias",
         subtitle = "Red line: True θ (causal effect)",
         x = "True CHP Bias (δ)", y = "Estimated Effect") +
    theme_bw() +
    scale_color_brewer(palette = "Set1")
  
  return(p)
}

plot_valid_iv_effect <- function(metrics) {
  valid_data <- metrics %>%
    filter(scenario == "Valid IV Proportion", theta_true != 0)
  
  if (nrow(valid_data) == 0) {
    message("No Valid IV Proportion scenario results to plot.")
    return(NULL)
  }
  
  p <- ggplot(valid_data, 
              aes(x = prop_valid, y = rmse, 
                  color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    labs(title = "Effect of Valid IV Proportion on RMSE",
         x = "Proportion of Valid IVs",
         y = "Root Mean Squared Error") +
    theme_bw() +
    theme(legend.position = "bottom") +
    scale_color_brewer(palette = "Set1")
  
  return(p)
}

plot_qq <- function(results_df) {
  qq_data <- results_df %>%
    filter(theta_true == 0, !is.na(pvalue)) %>%
    group_by(method) %>%
    arrange(pvalue) %>%
    mutate(
      expected = -log10(ppoints(n())),
      observed = -log10(pvalue)
    ) %>%
    ungroup()
  
  p <- ggplot(qq_data, aes(x = expected, y = observed)) +
    geom_point(alpha = 0.3, size = 0.5) +
    geom_abline(intercept = 0, slope = 1, 
                color = "red", linetype = "dashed", linewidth = 1) +
    facet_wrap(~ method, scales = "free") +
    labs(title = "QQ Plots for Type I Error Control",
         x = "Expected -log10(p-value)",
         y = "Observed -log10(p-value)") +
    theme_bw()
  
  return(p)
}

plot_se_calibration <- function(metrics) {
  se_data <- metrics %>%
    filter(theta_true != 0) %>%
    mutate(se_diff = mean_reported_se - empirical_se)
  
  p <- ggplot(se_data, 
              aes(x = method, y = se_ratio, fill = method)) +
    geom_boxplot() +
    geom_hline(yintercept = 1, linetype = "dashed", 
               color = "red", linewidth = 1) +
    labs(title = "Standard Error Calibration",
         subtitle = "Ratio of Reported SE to Empirical SE (should be ~1)",
         x = "Method", y = "SE Ratio") +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  return(p)
}

# ==================== 主运行函数 ====================

run_complete_simulation_study <- function(
    scenarios_to_run = NULL,
    n_cores = 4, 
    output_dir = "simulation_results_bmm",
    compiled_models = NULL,
    save_raw_results = TRUE,
    use_progress_bar = TRUE, 
    n_sim = 100) {
  
  if (!dir.exists(output_dir)) {
    dir.create(output_dir, recursive = TRUE)
    cat(sprintf("Created output directory: %s\n", output_dir))
  }
  
  cat("Defining simulation scenarios...\n")
  all_scenarios <- define_simulation_scenarios(n_sim)
  
  if (!is.null(scenarios_to_run)) {
    if (!all(scenarios_to_run %in% names(all_scenarios))) {
      stop("Some specified scenarios do not exist.")
    }
    all_scenarios <- all_scenarios[scenarios_to_run]
  }
  
  cat(sprintf("Total scenarios to run: %d\n", length(all_scenarios)))
  
  all_results <- list()
  all_metrics <- list()
  all_selections <- list()
  
  for (scenario_name in names(all_scenarios)) {
    cat(sprintf("\n=== Running scenario: %s ===\n", scenario_name))
    scenario_start_time <- Sys.time()
    
    scenario_df <- all_scenarios[[scenario_name]]
    cat(sprintf("Number of rows (param combos × reps): %d\n", nrow(scenario_df)))
    
    results <- run_scenario_parallel(
      scenario_df, 
      n_cores = n_cores,
      compiled_models = compiled_models,
      use_progress_bar = use_progress_bar
    )
    
    if (nrow(results) == 0) {
      warning(sprintf("No successful simulations for scenario: %s", scenario_name))
      next
    }
    
    if (save_raw_results) {
      saveRDS(results, 
              file.path(output_dir, paste0("raw_results_", scenario_name, ".rds")))
    }
    
    metrics <- calculate_performance_metrics(results)
    selection_stats <- calculate_model_selection_stats(results)
    
    write.csv(metrics, 
              file.path(output_dir, paste0("metrics_", scenario_name, ".csv")),
              row.names = FALSE)
    if (nrow(selection_stats) > 0) {
      write.csv(selection_stats,
                file.path(output_dir, paste0("selection_", scenario_name, ".csv")),
                row.names = FALSE)
    }
    
    all_results[[scenario_name]] <- results
    all_metrics[[scenario_name]] <- metrics
    all_selections[[scenario_name]] <- selection_stats
    
    scenario_time <- difftime(Sys.time(), scenario_start_time, units = "mins")
    cat(sprintf("Completed %s: %d simulations in %.1f minutes\n", 
                scenario_name, nrow(results)/9, scenario_time))
  }
  # 跑完baseline了，直接加载合并
  results <- readRDS("/home/yww/MR-MixBayes2/simulation/raw_results_baseline.rds")
  all_results[["Baseline"]] <- results
  all_metrics[["Baseline"]] <- calculate_performance_metrics(results)
  all_selections[["Baseline"]] <- calculate_model_selection_stats(results)
  cat("\nCombining all results...\n")
  combined_results <- do.call(rbind, all_results)
  combined_metrics <- do.call(rbind, all_metrics)
  combined_selections <- do.call(rbind, 
                                 all_selections[sapply(all_selections, nrow) > 0])
  
  saveRDS(combined_results, file.path(output_dir, "all_results.rds"))
  write.csv(combined_metrics, file.path(output_dir, "all_metrics.csv"),
            row.names = FALSE)
  if (nrow(combined_selections) > 0) {
    write.csv(combined_selections, file.path(output_dir, "all_selections.csv"),
              row.names = FALSE)
  }
  
  cat("\nGenerating visualizations...\n")
  
  tryCatch({
    generate_scenario_plots(
      results_df = combined_results,
      metrics_df = combined_metrics,
      selection_df = combined_selections,
      output_dir = output_dir
    )
  }, error = function(e) {
    warning(sprintf("Error generating visualizations: %s", e$message))
  })
  
  cat("\nGenerating summary report...\n")
  generate_summary_report(combined_metrics, combined_selections, output_dir)
  
  cat("\n=== Simulation study completed! ===\n")
  cat(sprintf("Results saved to: %s\n", output_dir))
  
  return(list(
    results = combined_results,
    metrics = combined_metrics,
    selections = combined_selections
  ))
}

# ==================== 汇总报告 ====================

generate_summary_report <- function(metrics, selection_stats, output_dir) {
  report_file <- file.path(output_dir, "summary_report.txt")
  sink(report_file)
  
  cat("========================================\n")
  cat("BMM SIMULATION STUDY SUMMARY REPORT\n")
  cat(paste("Generated:", Sys.time(), "\n"))
  cat("========================================\n\n")
  
  cat("1. TYPE I ERROR RATES (α = 0.05)\n")
  cat("-----------------------------------\n")
  type1_summary <- metrics %>%
    filter(metric_type == "Type I Error") %>%
    group_by(method) %>%
    summarise(
      n_scenarios = n(),
      mean_type1 = mean(rejection_rate, na.rm = TRUE),
      median_type1 = median(rejection_rate, na.rm = TRUE),
      min_type1 = min(rejection_rate, na.rm = TRUE),
      max_type1 = max(rejection_rate, na.rm = TRUE),
      sd_type1 = sd(rejection_rate, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(abs(mean_type1 - 0.05))
  
  print(type1_summary, n = Inf)
  
  cat("\n\n2. AVERAGE POWER BY METHOD\n")
  cat("-----------------------------------\n")
  power_summary <- metrics %>%
    filter(metric_type == "Power") %>%
    group_by(method) %>%
    summarise(
      n_scenarios = n(),
      mean_power = mean(rejection_rate, na.rm = TRUE),
      median_power = median(rejection_rate, na.rm = TRUE),
      min_power = min(rejection_rate, na.rm = TRUE),
      max_power = max(rejection_rate, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(desc(mean_power))
  
  print(power_summary, n = Inf)
  
  cat("\n\n3. BIAS AND RMSE SUMMARY\n")
  cat("-----------------------------------\n")
  accuracy_summary <- metrics %>%
    filter(theta_true != 0) %>%
    group_by(method) %>%
    summarise(
      n_scenarios = n(),
      mean_bias = mean(bias, na.rm = TRUE),
      mean_abs_bias = mean(abs(bias), na.rm = TRUE),
      mean_rmse = mean(rmse, na.rm = TRUE),
      median_rmse = median(rmse, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(mean_rmse)
  
  print(accuracy_summary, n = Inf)
  
  cat("\n\n4. COVERAGE PROBABILITY (Nominal = 0.95)\n")
  cat("-----------------------------------\n")
  coverage_summary <- metrics %>%
    filter(theta_true != 0) %>%
    group_by(method) %>%
    summarise(
      n_scenarios = n(),
      mean_coverage = mean(coverage, na.rm = TRUE),
      median_coverage = median(coverage, na.rm = TRUE),
      min_coverage = min(coverage, na.rm = TRUE),
      max_coverage = max(coverage, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(desc(mean_coverage))
  
  print(coverage_summary, n = Inf)
  
  cat("\n\n5. STANDARD ERROR CALIBRATION\n")
  cat("-----------------------------------\n")
  se_summary <- metrics %>%
    filter(theta_true != 0) %>%
    group_by(method) %>%
    summarise(
      mean_se_ratio = mean(se_ratio, na.rm = TRUE),
      median_se_ratio = median(se_ratio, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(abs(mean_se_ratio - 1))
  
  print(se_summary, n = Inf)
  
  cat("\n\n6. FAILURE RATES (NA proportion)\n")
  cat("-----------------------------------\n")
  na_summary <- metrics %>%
    group_by(method) %>%
    summarise(
      mean_na_rate = mean(na_rate, na.rm = TRUE),
      max_na_rate = max(na_rate, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(mean_na_rate)
  
  print(na_summary, n = Inf)
  
  if (nrow(selection_stats) > 0) {
    cat("\n\n7. BMM MODEL SELECTION SUMMARY\n")
    cat("-----------------------------------\n")
    cat("Overall model selection frequencies:\n")
    selection_overall <- selection_stats %>%
      summarise(
        n_scenarios = n(),
        mean_3comp = mean(prop_3comp, na.rm = TRUE),
        mean_4comp = mean(prop_4comp, na.rm = TRUE)
      )
    print(selection_overall)
    
    cat("\nBy CHP bias (delta):\n")
    if ("delta_true" %in% names(selection_stats)) {
      selection_by_delta <- selection_stats %>%
        group_by(delta_true) %>%
        summarise(
          n_scenarios = n(),
          mean_3comp = mean(prop_3comp, na.rm = TRUE),
          mean_4comp = mean(prop_4comp, na.rm = TRUE),
          mean_delta_est = mean(mean_delta_when_4comp, na.rm = TRUE),
          .groups = "drop"
        )
      print(selection_by_delta, n = Inf)
    }
  }
  
  cat("\n\n8. OVERALL PERFORMANCE RANKING\n")
  cat("-----------------------------------\n")
  overall_rank <- metrics %>%
    filter(theta_true != 0) %>%
    group_by(method) %>%
    summarise(
      avg_power = mean(rejection_rate, na.rm = TRUE),
      avg_rmse = mean(rmse, na.rm = TRUE),
      avg_coverage = mean(coverage, na.rm = TRUE),
      avg_bias = mean(abs(bias), na.rm = TRUE),
      failure_rate = mean(na_rate, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(
      composite_score = (avg_power * 0.3) + 
                       ((1 - avg_rmse) * 0.3) + 
                       (avg_coverage * 0.2) + 
                       ((1 - avg_bias) * 0.1) + 
                       ((1 - failure_rate) * 0.1)
    ) %>%
    arrange(desc(composite_score))
  
  print(overall_rank, n = Inf)
  
  cat("\n========================================\n")
  cat("END OF REPORT\n")
  cat("========================================\n")
  
  sink()
  
  cat(sprintf("Summary report saved to: %s\n", report_file))
}

# ==================== 快速测试函数 ====================

run_quick_test <- function(n_sim = 10, 
                           compiled_models = NULL,
                           n_cores = 2) {
  cat("Running quick test with", n_sim, "simulations per parameter combo...\n")
  
  # 简化场景
  param_grid <- data.frame(
    scenario_name = "Quick Test",
    theta_true = c(0, 0.2),
    delta_true = 0,
    prop_valid = 0.3,
    prop_valid_uhp = 0.2,
    prop_chp = 0,
    prop_chp_uhp = 0,
    prop_uhp = 0.1,
    n_x = 50000,
    n_y = 50000,
    J = 1000,
    rho_e = 0,
    stringsAsFactors = FALSE
  )
  
  # 重复n_sim次
  test_scenario <- do.call(rbind, lapply(1:n_sim, function(rep) {
    temp <- param_grid
    temp$rep_id <- rep
    temp
  }))
  
  test_scenario$prop_null <- 1 - (
    test_scenario$prop_valid + test_scenario$prop_valid_uhp +
    test_scenario$prop_chp + test_scenario$prop_chp_uhp +
    test_scenario$prop_uhp
  )
  
  cat(sprintf("Total simulations: %d (2 theta values × %d reps)\n", 
              nrow(test_scenario), n_sim))
  
  results <- run_scenario_parallel(test_scenario, 
                                   n_cores = n_cores,
                                   compiled_models = compiled_models,
                                   use_progress_bar = FALSE)
  
  metrics <- calculate_performance_metrics(results)
  selection_stats <- calculate_model_selection_stats(results)
  
  cat("\n=== Quick Test Results ===\n")
  
  desired_cols <- c("method", "theta_true", "n_sim", "mean_estimate", 
                    "bias", "rejection_rate", "coverage", "na_rate")
  available_cols <- desired_cols[desired_cols %in% names(metrics)]
  
  if (length(available_cols) > 0) {
    print(metrics[, available_cols, drop = FALSE])
  } else {
    cat("显示所有可用列:\n")
    print(metrics)
  }
  
  if (nrow(selection_stats) > 0) {
    cat("\n=== Model Selection ===\n")
    print(selection_stats)
  }
  
  tryCatch({
    p1 <- plot_type1_error(metrics)
    p2 <- plot_bias_comparison(results)
    
    if (!is.null(p1)) print(p1)
    if (!is.null(p2)) print(p2)
  }, error = function(e) {
    message("Visualization error: ", e$message)
  })
  
  return(list(
    results = results, 
    metrics = metrics, 
    selection = selection_stats
  ))
}

# ==================== 使用示例 ====================

# 先运行快速测试（推荐）
# cat("\n=== Running Quick Test First ===\n")
# quick_test_results <- run_quick_test(
#   n_sim = 10,
#   compiled_models = compiled_models,
#   n_cores = 4
# )

# 如果快速测试通过，运行完整模拟
full_results <- run_complete_simulation_study(
  n_cores = 50, 
  output_dir = '/home/yww/MR-MixBayes2/simulation', 
  compiled_models = compiled_models,
  n_sim = 100
)

################################################################################
# 关键修正总结：
# 1. ✅ define_simulation_scenarios() - 每个参数组合重复n_sim次
# 2. ✅ run_single_simulation() - 添加rep_id和所有变化的参数
# 3. ✅ calculate_performance_metrics() - 动态检测所有变化的参数并分组
# 4. ✅ 所有可视化函数 - 根据数据中实际存在的变量创建标签
# 5. ✅ run_scenario_parallel() - 添加诊断信息显示参数组合数和重复次数
# 
# 现在每个场景的metrics应该包含所有参数组合的独立结果，不会被合并！
################################################################################
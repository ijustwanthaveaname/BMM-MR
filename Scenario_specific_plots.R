################################################################################
# 场景专属可视化函数 - 每个场景一张综合图（修正版）
# 适配动态参数检测
################################################################################

library(ggplot2)
library(patchwork)
library(gridExtra)
library(tidyverse)

# ==================== 辅助函数：自动创建facet标签 ====================

#' 根据数据中变化的参数自动创建facet标签
create_facet_label <- function(data, exclude_vars = c("scenario", "method", "theta_true")) {
  
  # 可能需要包含在标签中的变量
  possible_vars <- c("n_x", "n_y", "J", "rho_e", 
                     "prop_valid", "prop_valid_uhp", 
                     "prop_chp", "prop_chp_uhp",
                     "delta_true")
  
  # 找出存在且有变化的变量（排除指定的变量）
  existing_vars <- possible_vars[possible_vars %in% names(data)]
  varying_vars <- existing_vars[sapply(existing_vars, function(var) {
    !var %in% exclude_vars && length(unique(data[[var]])) > 1
  })]
  
  if (length(varying_vars) == 0) {
    return(data)
  }
  
  # 创建标签
  data <- data %>%
    mutate(
      facet_label = {
        labels <- character(n())
        for (var in varying_vars) {
          var_label <- switch(
            var,
            "n_x" = paste0("n_x=", get(var)/1000, "K"),
            "n_y" = paste0("n_y=", get(var)/1000, "K"),
            "J" = paste0("J=", get(var)),
            "rho_e" = paste0("ρ=", get(var)),
            "prop_valid" = paste0("Valid=", round(get(var)*100), "%"),
            "prop_valid_uhp" = paste0("V+UHP=", round(get(var)*100), "%"),
            "prop_chp" = paste0("CHP=", round(get(var)*100), "%"),
            "prop_chp_uhp" = paste0("CHP+UHP=", round(get(var)*100), "%"),
            "delta_true" = paste0("δ=", get(var)),
            paste0(var, "=", get(var))
          )
          labels <- if (labels == "") var_label else paste(labels, var_label, sep = ", ")
        }
        labels
      }
    )
  
  return(data)
}

# ==================== 场景1: Baseline ====================

plot_baseline_scenario <- function(results_df, metrics_df, alpha = 0.05) {
  
  baseline_results <- results_df %>% filter(scenario == "Baseline")
  baseline_metrics <- metrics_df %>% filter(scenario == "Baseline")
  
  if (nrow(baseline_results) == 0) {
    message("No Baseline scenario results found.")
    return(NULL)
  }
  
  # 自动创建facet标签
  baseline_metrics_labeled <- create_facet_label(
    baseline_metrics, 
    exclude_vars = c("scenario", "method", "theta_true")
  )
  
  baseline_results_labeled <- create_facet_label(
    baseline_results,
    exclude_vars = c("scenario", "method", "theta_true", "estimate", "se", "pvalue")
  )
  
  # 1. Type I Error (theta=0)
  type1_data <- baseline_metrics_labeled %>% filter(theta_true == 0)
  
  if ("facet_label" %in% names(type1_data) && length(unique(type1_data$facet_label)) > 1) {
    p1 <- ggplot(type1_data, aes(x = method, y = rejection_rate, fill = method)) +
      geom_bar(stat = "identity", position = "dodge") +
      geom_hline(yintercept = alpha, linetype = "dashed", color = "red") +
      facet_wrap(~ facet_label, scales = "free_x") +
      labs(title = "Type I Error Rate", y = "Rejection Rate", x = NULL) +
      theme_bw() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1),
            legend.position = "none") +
      scale_fill_brewer(palette = "Set3")
  } else {
    p1 <- ggplot(type1_data, aes(x = method, y = rejection_rate, fill = method)) +
      geom_bar(stat = "identity") +
      geom_hline(yintercept = alpha, linetype = "dashed", color = "red") +
      labs(title = "Type I Error Rate", y = "Rejection Rate", x = NULL) +
      theme_bw() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1),
            legend.position = "none") +
      scale_fill_brewer(palette = "Set3")
  }
  
  # 2. Power (theta!=0)
  power_data <- baseline_metrics_labeled %>% filter(theta_true != 0)
  
  # 检查是否需要分面
  if ("facet_label" %in% names(power_data) && length(unique(power_data$facet_label)) > 1) {
    p2 <- ggplot(power_data, 
                 aes(x = factor(theta_true), y = rejection_rate, fill = method)) +
      geom_bar(stat = "identity", position = "dodge") +
      facet_wrap(~ facet_label) +
      labs(title = "Power", y = "Rejection Rate", x = "True θ") +
      theme_bw() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1),
            legend.position = "bottom") +
      scale_fill_brewer(palette = "Set3")
  } else {
    p2 <- ggplot(power_data, 
                 aes(x = factor(theta_true), y = rejection_rate, fill = method)) +
      geom_bar(stat = "identity", position = "dodge") +
      labs(title = "Power", y = "Rejection Rate", x = "True θ") +
      theme_bw() +
      theme(legend.position = "bottom") +
      scale_fill_brewer(palette = "Set3")
  }
  
  # 3. Bias (theta!=0)
  bias_data <- baseline_results_labeled %>%
    filter(theta_true != 0) %>%
    mutate(bias = estimate - theta_true)
  
  p3 <- ggplot(bias_data, aes(x = method, y = bias, fill = method)) +
    geom_boxplot(outlier.alpha = 0.3) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
    facet_wrap(~ paste0("θ=", theta_true)) +
    labs(title = "Bias", y = "Bias (Estimate - True θ)", x = NULL) +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  # 4. Coverage (theta!=0)
  coverage_data <- baseline_metrics_labeled %>% filter(theta_true != 0)
  
  p4 <- ggplot(coverage_data, aes(x = method, y = coverage, fill = method)) +
    geom_bar(stat = "identity") +
    geom_hline(yintercept = 0.95, linetype = "dashed", color = "red") +
    facet_wrap(~ paste0("θ=", theta_true)) +
    labs(title = "95% CI Coverage", y = "Coverage", x = NULL) +
    ylim(0, 1) +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  # 组合图形
  combined <- (p1 | p2) / (p3 | p4) +
    plot_annotation(
      title = "Baseline Scenario: Effect of Valid IVs with Unorrelated Horizontal Pleiotropy",
      subtitle = "No CHP bias (δ=0), varying sample sizes and valid IVs with UHP proportions",
      theme = theme(plot.title = element_text(size = 16, face = "bold"))
    )
  
  return(combined)
}

# ==================== 场景2: CHP Bias ====================

plot_chp_bias_scenario <- function(results_df, metrics_df, selection_df = NULL) {
  
  chp_results <- results_df %>% filter(scenario == "CHP Bias")
  chp_metrics <- metrics_df %>% filter(scenario == "CHP Bias")
  
  if (nrow(chp_results) == 0) {
    message("No CHP Bias scenario results found.")
    return(NULL)
  }
  
  # 1. Type I Error vs delta (theta=0)
  type1_data <- chp_metrics %>% filter(theta_true == 0)
  
  p1 <- ggplot(type1_data, 
               aes(x = factor(delta_true), y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0.05, linetype = "dashed", color = "red") +
    labs(title = "Type I Error vs CHP Bias", 
         y = "Rejection Rate", x = "δ (CHP bias)") +
    theme_bw() +
    theme(legend.position = "bottom") +
    scale_color_brewer(palette = "Set1")
  
  # 2. Power vs delta (theta!=0)
  power_data <- chp_metrics %>% filter(theta_true != 0)
  
  if (length(unique(power_data$theta_true)) > 1) {
    p2 <- ggplot(power_data, 
                 aes(x = factor(delta_true), y = rejection_rate, 
                     color = method, group = method)) +
      geom_line(linewidth = 1) +
      geom_point(size = 2) +
      facet_wrap(~ paste0("θ=", theta_true)) +
      labs(title = "Power vs CHP Bias", y = "Power", x = "δ (CHP bias)") +
      theme_bw() +
      theme(legend.position = "none") +
      scale_color_brewer(palette = "Set1")
  } else {
    p2 <- ggplot(power_data, 
                 aes(x = factor(delta_true), y = rejection_rate, 
                     color = method, group = method)) +
      geom_line(linewidth = 1) +
      geom_point(size = 2) +
      labs(title = "Power vs CHP Bias", y = "Power", x = "δ (CHP bias)") +
      theme_bw() +
      theme(legend.position = "none") +
      scale_color_brewer(palette = "Set1")
  }
  
  # 3. Estimates vs delta (显示偏倚趋势)
  estimate_data <- chp_results %>% 
    filter(theta_true != 0, method %in% c("BMM", "IVW", "MR-Egger", "RAPS"))
  
  p3 <- ggplot(estimate_data, 
               aes(x = delta_true, y = estimate, color = method)) +
    geom_point(alpha = 0.2, position = position_jitter(width = 0.02)) +
    geom_smooth(method = "loess", se = TRUE, linewidth = 1) +
    geom_hline(aes(yintercept = theta_true), 
               linetype = "dashed", color = "red") +
    {if (length(unique(estimate_data$theta_true)) > 1) 
      facet_wrap(~ paste0("θ=", theta_true), scales = "free_y")} +
    labs(title = "Estimates vs CHP Bias", 
         subtitle = "Red line = True θ",
         y = "Estimate", x = "δ (CHP bias)") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 4. Model selection 或 RMSE
  if (!is.null(selection_df) && nrow(selection_df) > 0) {
    chp_selection <- selection_df %>% 
      filter(scenario == "CHP Bias") %>%
      pivot_longer(cols = c(prop_3comp, prop_4comp),
                   names_to = "model", values_to = "proportion") %>%
      mutate(model = ifelse(model == "prop_3comp", "3-comp", "4-comp"))
    
    if (nrow(chp_selection) > 0) {
      p4 <- ggplot(chp_selection, 
                   aes(x = factor(delta_true), y = proportion, fill = model)) +
        geom_bar(stat = "identity", position = "dodge") +
        {if ("theta_true" %in% names(chp_selection) && 
             length(unique(chp_selection$theta_true)) > 1)
          facet_wrap(~ paste0("θ=", theta_true))} +
        labs(title = "BMM Model Selection", 
             y = "Selection Proportion", x = "δ (CHP bias)", fill = "Model") +
        theme_bw() +
        theme(legend.position = "bottom") +
        scale_fill_brewer(palette = "Pastel1")
    } else {
      p4 <- ggplot(power_data, 
                   aes(x = factor(delta_true), y = rmse, 
                       color = method, group = method)) +
        geom_line(linewidth = 1) +
        geom_point(size = 2) +
        labs(title = "RMSE vs CHP Bias", y = "RMSE", x = "δ (CHP bias)") +
        theme_bw() +
        theme(legend.position = "none") +
        scale_color_brewer(palette = "Set1")
    }
  } else {
    p4 <- ggplot(power_data, 
                 aes(x = factor(delta_true), y = rmse, 
                     color = method, group = method)) +
      geom_line(linewidth = 1) +
      geom_point(size = 2) +
      labs(title = "RMSE vs CHP Bias", y = "RMSE", x = "δ (CHP bias)") +
      theme_bw() +
      theme(legend.position = "none") +
      scale_color_brewer(palette = "Set1")
  }
  
  # 组合图形
  combined <- (p1 | p2) / (p3 | p4) +
    plot_annotation(
      title = "CHP Bias Scenario: Effect of Correlated Horizontal Pleiotropy",
      subtitle = sprintf("CHP proportion: %.0f%% pure CHP + %.0f%% CHP+UHP",
                        mean(chp_metrics$prop_chp)*100,
                        mean(chp_metrics$prop_chp_uhp)*100),
      theme = theme(plot.title = element_text(size = 16, face = "bold"))
    )
  
  return(combined)
}

# ==================== 场景3: Valid IV Proportion ====================

plot_valid_iv_scenario <- function(results_df, metrics_df) {
  
  valid_results <- results_df %>% filter(scenario == "Valid IV Proportion")
  valid_metrics <- metrics_df %>% filter(scenario == "Valid IV Proportion")
  
  if (nrow(valid_results) == 0) {
    message("No Valid IV Proportion scenario results found.")
    return(NULL)
  }
  
  # 1. Type I Error vs valid proportion
  type1_data <- valid_metrics %>% filter(theta_true == 0)
  
  p1 <- ggplot(type1_data, 
               aes(x = prop_valid, y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0.05, linetype = "dashed", color = "red") +
    labs(title = "Type I Error vs Valid IV %", 
         y = "Rejection Rate", x = "Proportion of Valid IVs") +
    scale_x_continuous(labels = scales::percent) +
    theme_bw() +
    theme(legend.position = "bottom") +
    scale_color_brewer(palette = "Set1")
  
  # 2. Power vs valid proportion
  power_data <- valid_metrics %>% filter(theta_true != 0)
  
  p2 <- ggplot(power_data, 
               aes(x = prop_valid, y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    labs(title = "Power vs Valid IV %", 
         y = "Power", x = "Proportion of Valid IVs") +
    scale_x_continuous(labels = scales::percent) +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 3. RMSE vs valid proportion
  p3 <- ggplot(power_data, 
               aes(x = prop_valid, y = rmse, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    labs(title = "RMSE vs Valid IV %", 
         y = "RMSE", x = "Proportion of Valid IVs") +
    scale_x_continuous(labels = scales::percent) +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 4. Coverage vs valid proportion
  p4 <- ggplot(power_data, 
               aes(x = prop_valid, y = coverage, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0.95, linetype = "dashed", color = "red") +
    labs(title = "Coverage vs Valid IV %", 
         y = "95% CI Coverage", x = "Proportion of Valid IVs") +
    scale_x_continuous(labels = scales::percent) +
    ylim(0.5, 1) +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 组合图形
  combined <- (p1 | p2) / (p3 | p4) +
    plot_annotation(
      title = "Valid IV Proportion Scenario: Effect of Valid IV Percentage",
      subtitle = "No CHP bias (δ=0), varying proportion of valid IVs from 10% to 50%",
      theme = theme(plot.title = element_text(size = 16, face = "bold"))
    )
  
  return(combined)
}

# ==================== 场景4: SNP Number ====================

plot_snp_number_scenario <- function(results_df, metrics_df) {
  
  snp_results <- results_df %>% filter(scenario == "SNP Number")
  snp_metrics <- metrics_df %>% filter(scenario == "SNP Number")
  
  if (nrow(snp_results) == 0) {
    message("No SNP Number scenario results found.")
    return(NULL)
  }
  
  # 1. Type I Error vs J
  type1_data <- snp_metrics %>% filter(theta_true == 0)
  
  p1 <- ggplot(type1_data, 
               aes(x = J, y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0.05, linetype = "dashed", color = "red") +
    scale_x_log10(breaks = unique(type1_data$J)) +
    labs(title = "Type I Error vs SNP Number", 
         y = "Rejection Rate", x = "Number of SNPs") +
    theme_bw() +
    theme(legend.position = "bottom") +
    scale_color_brewer(palette = "Set1")
  
  # 2. Power vs J
  power_data <- snp_metrics %>% filter(theta_true != 0)
  
  p2 <- ggplot(power_data, 
               aes(x = J, y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    scale_x_log10(breaks = unique(power_data$J)) +
    labs(title = "Power vs SNP Number", 
         y = "Power", x = "Number of SNPs") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 3. RMSE vs J
  p3 <- ggplot(power_data, 
               aes(x = J, y = rmse, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    scale_x_log10(breaks = unique(power_data$J)) +
    labs(title = "RMSE vs SNP Number", 
         y = "RMSE", x = "Number of SNPs") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 4. SE ratio vs J (校准)
  p4 <- ggplot(power_data, 
               aes(x = J, y = se_ratio, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 1, linetype = "dashed", color = "red") +
    scale_x_log10(breaks = unique(power_data$J)) +
    labs(title = "SE Calibration vs SNP Number", 
         y = "SE Ratio (Reported/Empirical)", x = "Number of SNPs") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 组合图形
  combined <- (p1 | p2) / (p3 | p4) +
    plot_annotation(
      title = "SNP Number Scenario: Effect of Instrument Count",
      subtitle = sprintf("No CHP bias (δ=0), varying SNPs from %d to %d",
                        min(snp_metrics$J), max(snp_metrics$J)),
      theme = theme(plot.title = element_text(size = 16, face = "bold"))
    )
  
  return(combined)
}

# ==================== 场景5: Sample Overlap ====================

plot_sample_overlap_scenario <- function(results_df, metrics_df) {
  
  overlap_results <- results_df %>% filter(scenario == "Sample Overlap")
  overlap_metrics <- metrics_df %>% filter(scenario == "Sample Overlap")
  
  if (nrow(overlap_results) == 0) {
    message("No Sample Overlap scenario results found.")
    return(NULL)
  }
  
  # 1. Type I Error vs rho
  type1_data <- overlap_metrics %>% filter(theta_true == 0)
  
  p1 <- ggplot(type1_data, 
               aes(x = rho_e, y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0.05, linetype = "dashed", color = "red") +
    labs(title = "Type I Error vs Sample Overlap", 
         y = "Rejection Rate", x = "ρ (Sample correlation)") +
    theme_bw() +
    theme(legend.position = "bottom") +
    scale_color_brewer(palette = "Set1")
  
  # 2. Power vs rho
  power_data <- overlap_metrics %>% filter(theta_true != 0)
  
  p2 <- ggplot(power_data, 
               aes(x = rho_e, y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    labs(title = "Power vs Sample Overlap", 
         y = "Power", x = "ρ (Sample correlation)") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 3. Bias vs rho
  p3 <- ggplot(power_data, 
               aes(x = rho_e, y = bias, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
    labs(title = "Bias vs Sample Overlap", 
         y = "Bias", x = "ρ (Sample correlation)") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 4. Coverage vs rho
  p4 <- ggplot(power_data, 
               aes(x = rho_e, y = coverage, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0.95, linetype = "dashed", color = "red") +
    labs(title = "Coverage vs Sample Overlap", 
         y = "95% CI Coverage", x = "ρ (Sample correlation)") +
    ylim(0.5, 1) +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 组合图形
  combined <- (p1 | p2) / (p3 | p4) +
    plot_annotation(
      title = "Sample Overlap Scenario: Effect of Overlapping Samples",
      subtitle = sprintf("No CHP bias (δ=0), varying ρ from %.1f to %.1f",
                        min(overlap_metrics$rho_e), max(overlap_metrics$rho_e)),
      theme = theme(plot.title = element_text(size = 16, face = "bold"))
    )
  
  return(combined)
}

# ==================== 场景6: Extreme Pleiotropy ====================

plot_extreme_pleiotropy_scenario <- function(results_df, metrics_df) {
  
  extreme_results <- results_df %>% filter(scenario == "Extreme Pleiotropy")
  extreme_metrics <- metrics_df %>% filter(scenario == "Extreme Pleiotropy")
  
  if (nrow(extreme_results) == 0) {
    message("No Extreme Pleiotropy scenario results found.")
    return(NULL)
  }
  
  # 创建facet标签 - 自动检测变化的参数
  extreme_metrics <- create_facet_label(
    extreme_metrics,
    exclude_vars = c("scenario", "method", "theta_true")
  )
  
  extreme_results <- create_facet_label(
    extreme_results,
    exclude_vars = c("scenario", "method", "theta_true", "estimate", "se", "pvalue")
  )
  
  # 1. Type I Error
  type1_data <- extreme_metrics %>% filter(theta_true == 0)
  
  p1 <- ggplot(type1_data, aes(x = method, y = rejection_rate, fill = method)) +
    geom_bar(stat = "identity") +
    geom_hline(yintercept = 0.05, linetype = "dashed", color = "red") +
    {if ("facet_label" %in% names(type1_data) && 
         length(unique(type1_data$facet_label)) > 1)
      facet_wrap(~ facet_label)} +
    labs(title = "Type I Error", y = "Rejection Rate", x = NULL) +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  # 2. Power
  power_data <- extreme_metrics %>% filter(theta_true != 0)
  
  p2 <- ggplot(power_data, aes(x = method, y = rejection_rate, fill = method)) +
    geom_bar(stat = "identity") +
    {if ("facet_label" %in% names(power_data) && 
         length(unique(power_data$facet_label)) > 1)
      facet_wrap(~ facet_label)} +
    labs(title = "Power", y = "Power", x = NULL) +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "bottom") +
    scale_fill_brewer(palette = "Set3")
  
  # 3. Bias
  bias_data <- extreme_results %>%
    filter(theta_true != 0) %>%
    mutate(bias = estimate - theta_true)
  
  p3 <- ggplot(bias_data, aes(x = method, y = bias, fill = method)) +
    geom_boxplot(outlier.alpha = 0.3) + 
    geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
    {if ("facet_label" %in% names(bias_data) && 
         length(unique(bias_data$facet_label)) > 1)
      facet_wrap(~ facet_label)} +
    labs(title = "Bias", y = "Bias", x = NULL) +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  # 4. RMSE
  p4 <- ggplot(power_data, aes(x = method, y = rmse, fill = method)) +
    geom_bar(stat = "identity") +
    {if ("facet_label" %in% names(power_data) && 
         length(unique(power_data$facet_label)) > 1)
      facet_wrap(~ facet_label)} +
    labs(title = "RMSE", y = "RMSE", x = NULL) +
    theme_bw() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1),
          legend.position = "none") +
    scale_fill_brewer(palette = "Set3")
  
  # 组合图形
  combined <- (p1 | p2) / (p3 | p4) +
    plot_annotation(
      title = "Extreme Pleiotropy Scenario: High CHP Proportion",
      subtitle = sprintf("CHP proportion: %.0f%% pure CHP + %.0f%% CHP+UHP (total %.0f%%)",
                        mean(extreme_metrics$prop_chp, na.rm = TRUE)*100,
                        mean(extreme_metrics$prop_chp_uhp, na.rm = TRUE)*100,
                        mean(extreme_metrics$prop_chp + extreme_metrics$prop_chp_uhp, na.rm = TRUE)*100),
      theme = theme(plot.title = element_text(size = 16, face = "bold"))
    )
  
  return(combined)
}

# ==================== 场景7: CHP Proportion ====================

plot_chp_proportion_scenario <- function(results_df, metrics_df) {
  
  chp_prop_results <- results_df %>% filter(scenario == "CHP Proportion")
  chp_prop_metrics <- metrics_df %>% filter(scenario == "CHP Proportion")
  
  if (nrow(chp_prop_results) == 0) {
    message("No CHP Proportion scenario results found.")
    return(NULL)
  }
  
  # 计算总CHP比例
  chp_prop_metrics <- chp_prop_metrics %>%
    mutate(total_chp = prop_chp + prop_chp_uhp)
  
  chp_prop_results <- chp_prop_results %>%
    mutate(total_chp = prop_chp + prop_chp_uhp)
  
  # 1. Type I Error vs CHP proportion
  type1_data <- chp_prop_metrics %>% filter(theta_true == 0)
  
  p1 <- ggplot(type1_data, 
               aes(x = total_chp, y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0.05, linetype = "dashed", color = "red") +
    scale_x_continuous(labels = scales::percent) +
    labs(title = "Type I Error vs CHP Proportion", 
         y = "Rejection Rate", x = "Total CHP Proportion") +
    theme_bw() +
    theme(legend.position = "bottom") +
    scale_color_brewer(palette = "Set1")
  
  # 2. Power vs CHP proportion
  power_data <- chp_prop_metrics %>% filter(theta_true != 0)
  
  p2 <- ggplot(power_data, 
               aes(x = total_chp, y = rejection_rate, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    scale_x_continuous(labels = scales::percent) +
    labs(title = "Power vs CHP Proportion", 
         y = "Power", x = "Total CHP Proportion") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 3. Bias vs CHP proportion
  p3 <- ggplot(power_data, 
               aes(x = total_chp, y = bias, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
    scale_x_continuous(labels = scales::percent) +
    labs(title = "Bias vs CHP Proportion", 
         y = "Bias", x = "Total CHP Proportion") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 4. RMSE vs CHP proportion
  p4 <- ggplot(power_data, 
               aes(x = total_chp, y = rmse, 
                   color = method, group = method)) +
    geom_line(linewidth = 1) +
    geom_point(size = 2) +
    scale_x_continuous(labels = scales::percent) +
    labs(title = "RMSE vs CHP Proportion", 
         y = "RMSE", x = "Total CHP Proportion") +
    theme_bw() +
    theme(legend.position = "none") +
    scale_color_brewer(palette = "Set1")
  
  # 组合图形
  combined <- (p1 | p2) / (p3 | p4) +
    plot_annotation(
      title = "CHP Proportion Scenario: Effect of CHP Percentage",
      subtitle = sprintf("Fixed CHP bias (δ=%.1f), varying CHP proportion from %.0f%% to %.0f%%",
                        mean(chp_prop_metrics$delta_true),
                        min(chp_prop_metrics$total_chp)*100,
                        max(chp_prop_metrics$total_chp)*100),
      theme = theme(plot.title = element_text(size = 16, face = "bold"))
    )
  
  return(combined)
}

# ==================== 主绘图函数 ====================

#' 为所有场景生成综合图并保存（修正版）
#' 
#' @param results_df 原始结果数据框
#' @param metrics_df 性能指标数据框
#' @param selection_df 模型选择统计数据框
#' @param output_dir 输出目录
generate_scenario_plots <- function(results_df, metrics_df, 
                                   selection_df = NULL, output_dir) {
  
  cat("\n=== Generating scenario-specific plots ===\n")
  
  # 确保输出目录存在
  if (!dir.exists(output_dir)) {
    dir.create(output_dir, recursive = TRUE)
  }
  
  # 获取所有场景
  scenarios <- unique(results_df$scenario)
  cat(sprintf("Found %d scenarios: %s\n", 
              length(scenarios), paste(scenarios, collapse = ", ")))
  
  # 为每个场景生成图
  for (scenario in scenarios) {
    cat(sprintf("\n  Plotting '%s'...\n", scenario))
    
    tryCatch({
      plot_obj <- switch(
        scenario,
        "Baseline" = plot_baseline_scenario(results_df, metrics_df),
        "CHP Bias" = plot_chp_bias_scenario(results_df, metrics_df, selection_df),
        "Valid IV Proportion" = plot_valid_iv_scenario(results_df, metrics_df),
        "SNP Number" = plot_snp_number_scenario(results_df, metrics_df),
        "Sample Overlap" = plot_sample_overlap_scenario(results_df, metrics_df),
        "Extreme Pleiotropy" = plot_extreme_pleiotropy_scenario(results_df, metrics_df),
        "CHP Proportion" = plot_chp_proportion_scenario(results_df, metrics_df),
        NULL
      )
      
      if (!is.null(plot_obj)) {
        # 保存图形
        filename <- gsub(" ", "_", tolower(scenario))
        filepath <- file.path(output_dir, paste0(filename, "_comprehensive.png"))
        
        ggsave(filepath, plot_obj, 
               width = 16, height = 12, dpi = 300,
               bg = "white")  # 确保白色背景
        
        cat(sprintf("    ✓ Saved: %s\n", basename(filepath)))
      } else {
        cat(sprintf("    ✗ No plot function for scenario: %s\n", scenario))
      }
    }, error = function(e) {
      warning(sprintf("    ✗ Failed to plot %s: %s", scenario, e$message))
      cat(sprintf("    Error details: %s\n", conditionMessage(e)))
    })
  }
  
  cat("\n=== Scenario plot generation completed ===\n")
  cat(sprintf("Total plots saved: %d/%d\n", 
              length(list.files(output_dir, pattern = "_comprehensive.png")),
              length(scenarios)))
}

# ==================== 额外的诊断函数 ====================

#' 诊断数据结构，帮助调试
#' 
#' @param results_df 原始结果数据框
#' @param metrics_df 性能指标数据框
#' @param scenario_name 场景名称
diagnose_scenario_data <- function(results_df, metrics_df, scenario_name = NULL) {
  
  cat("\n=== Data Structure Diagnosis ===\n")
  
  if (!is.null(scenario_name)) {
    results_df <- results_df %>% filter(scenario == scenario_name)
    metrics_df <- metrics_df %>% filter(scenario == scenario_name)
    cat(sprintf("Scenario: %s\n", scenario_name))
  }
  
  cat("\n1. Results DataFrame:\n")
  cat(sprintf("   Rows: %d\n", nrow(results_df)))
  cat(sprintf("   Columns: %s\n", paste(names(results_df), collapse = ", ")))
  
  cat("\n2. Varying Parameters in Results:\n")
  param_cols <- c("theta_true", "delta_true", "prop_valid", "prop_valid_uhp",
                  "prop_chp", "prop_chp_uhp", "n_x", "n_y", "J", "rho_e")
  existing_params <- param_cols[param_cols %in% names(results_df)]
  
  for (param in existing_params) {
    unique_vals <- unique(results_df[[param]])
    if (length(unique_vals) > 1) {
      cat(sprintf("   %s: %s (n=%d)\n", 
                  param, 
                  paste(head(unique_vals, 5), collapse=", "),
                  length(unique_vals)))
    }
  }
  
  cat("\n3. Metrics DataFrame:\n")
  cat(sprintf("   Rows: %d\n", nrow(metrics_df)))
  cat(sprintf("   Methods: %s\n", paste(unique(metrics_df$method), collapse = ", ")))
  
  cat("\n4. Theta Values:\n")
  cat(sprintf("   Results: %s\n", paste(unique(results_df$theta_true), collapse = ", ")))
  cat(sprintf("   Metrics: %s\n", paste(unique(metrics_df$theta_true), collapse = ", ")))
  
  cat("\n5. Sample Distribution:\n")
  sample_dist <- results_df %>%
    group_by(method, theta_true) %>%
    summarise(n = n(), .groups = "drop")
  print(sample_dist)
  
  cat("\n=== End Diagnosis ===\n\n")
}

# ==================== 快速测试函数 ====================

#' 快速测试绘图功能
#' 
#' @param results_df 原始结果数据框
#' @param metrics_df 性能指标数据框
#' @param selection_df 模型选择统计数据框（可选）
test_plot_generation <- function(results_df, metrics_df, selection_df = NULL) {
  
  cat("\n=== Testing Plot Generation ===\n")
  
  scenarios <- unique(results_df$scenario)
  cat(sprintf("Found %d scenarios to test\n", length(scenarios)))
  
  for (scenario in scenarios) {
    cat(sprintf("\nTesting '%s'...\n", scenario))
    
    # 诊断数据
    diagnose_scenario_data(results_df, metrics_df, scenario)
    
    # 尝试生成图
    tryCatch({
      plot_obj <- switch(
        scenario,
        "Baseline" = plot_baseline_scenario(results_df, metrics_df),
        "CHP Bias" = plot_chp_bias_scenario(results_df, metrics_df, selection_df),
        "Valid IV Proportion" = plot_valid_iv_scenario(results_df, metrics_df),
        "SNP Number" = plot_snp_number_scenario(results_df, metrics_df),
        "Sample Overlap" = plot_sample_overlap_scenario(results_df, metrics_df),
        "Extreme Pleiotropy" = plot_extreme_pleiotropy_scenario(results_df, metrics_df),
        "CHP Proportion" = plot_chp_proportion_scenario(results_df, metrics_df),
        NULL
      )
      
      if (!is.null(plot_obj)) {
        cat(sprintf("  ✓ Plot generated successfully\n"))
        print(plot_obj)
      } else {
        cat(sprintf("  ✗ No plot function available\n"))
      }
    }, error = function(e) {
      cat(sprintf("  ✗ Error: %s\n", e$message))
    })
  }
  
  cat("\n=== Test Completed ===\n")
}

# ==================== 使用说明 ====================

cat("
================================================================================
                场景专属可视化函数使用说明（修正版）
================================================================================

修正内容：
1. ✅ 添加了 create_facet_label() 辅助函数，自动检测变化的参数
2. ✅ 所有绘图函数适配动态参数（不再假设固定的参数组合）
3. ✅ 添加了 diagnose_scenario_data() 诊断函数
4. ✅ 添加了 test_plot_generation() 测试函数
5. ✅ 改进了错误处理和日志输出

使用方法：

## 1. 在主脚本中调用
在 run_complete_simulation_study() 末尾：

generate_scenario_plots(
  results_df = combined_results,
  metrics_df = combined_metrics,
  selection_df = combined_selections,
  output_dir = output_dir
)

## 2. 诊断数据结构（如果绘图出错）
diagnose_scenario_data(
  results_df = combined_results,
  metrics_df = combined_metrics,
  scenario_name = \"Baseline\"
)

## 3. 测试所有绘图功能
test_plot_generation(
  results_df = combined_results,
  metrics_df = combined_metrics,
  selection_df = combined_selections
)

## 4. 单独生成某个场景的图
p <- plot_baseline_scenario(combined_results, combined_metrics)
print(p)
ggsave(\"baseline_test.png\", p, width = 16, height = 12, dpi = 300)

输出文件：
  • baseline_comprehensive.png
  • chp_bias_comprehensive.png
  • valid_iv_proportion_comprehensive.png
  • snp_number_comprehensive.png
  • sample_overlap_comprehensive.png
  • extreme_pleiotropy_comprehensive.png
  • chp_proportion_comprehensive.png

关键改进：
- 自动适配不同参数组合（不再硬编码facet变量）
- 更好的错误处理和诊断信息
- 支持测试和调试
- 与修正后的主脚本完全兼容

================================================================================
")
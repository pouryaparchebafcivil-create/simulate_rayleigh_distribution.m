function [results, sim_info] = simulate_rayleigh_distribution(varargin)
%SIMULATE_RAYLEIGH_DISTRIBUTION Compare simulated vs. analytical Rayleigh PDF & CDF.
%
%   [results, sim_info] = simulate_rayleigh_distribution()
%   [results, sim_info] = simulate_rayleigh_distribution(sigma_values, Name, Value, ...)
%
%   Rayleigh distribution (scale parameter sigma > 0):
%     PDF: f_X(x) = (x / sigma^2) * exp(-x^2 / (2 * sigma^2)),  x > 0 (0 else)
%     CDF: F_X(x) = 1 - exp(-x^2 / (2 * sigma^2)),              x > 0 (0 else)
%
%   Inputs (all optional):
%     sigma_values - Positive finite real numeric scalar/vector (default: 1.0).
%                    Deduplicated and sorted ascending.
%     'NumSamples' - Positive integer scalar <= flintmax (default: 100000).
%     'Seed'       - Integer scalar in [0, 2^32-1], 'shuffle', or [] to use
%                    the global RNG stream unchanged (default: 42).
%     'PlotResults'- Logical or 0/1 scalar to render 2x2 diagnostics (default: true).
%     'Verbose'    - Logical or 0/1 scalar to display summary tables (default: true).
%
%   Outputs:
%     results  - Struct with fields MomentsTable, GoodnessTable, and PerSigma.
%     sim_info - Struct with fields Seed, Algorithm, SigmaValues, NumSamples,
%                AllKSPassed, MaxKS, ElapsedSec, and FigureHandle.
%
%   Toolbox-free, vectorized, overflow-safe, and R2016b-R2025b compatible.

%% 1. Parse & Validate Inputs
p = inputParser;
p.FunctionName = mfilename;

addOptional(p,  'sigma_values', 1.0,    @isValidSigma);
addParameter(p, 'NumSamples',   100000, @isValidNumSamples);
addParameter(p, 'Seed',         42,     @isValidSeed);
addParameter(p, 'PlotResults',  true,   @isValidFlag);
addParameter(p, 'Verbose',      true,   @isValidFlag);

parse(p, varargin{:});

sigma_values = unique(double(full(p.Results.sigma_values(:).')), 'sorted');
N            = double(full(p.Results.NumSamples));
seed_in      = p.Results.Seed;
plot_results = logical(p.Results.PlotResults);
verbose      = logical(p.Results.Verbose);

M            = 500;   % Analytical curve evaluation points
max_ecdf_pts = 1500;  % Max ECDF / residual points retained per sigma

%% 2. Configure Isolated RandStream
if isnumeric(seed_in) && isempty(seed_in)
    stream = RandStream.getGlobalStream();
elseif ischar(seed_in) || (isstring(seed_in) && isscalar(seed_in))
    stream = RandStream('mt19937ar', 'Seed', 'shuffle');
else
    stream = RandStream('mt19937ar', 'Seed', double(full(seed_in)));
end
seed_used = stream.Seed;
alg_used  = stream.Type;

%% 3. Preallocate Storage & Begin Compute Timer
t_start = tic;

num_sigmas        = numel(sigma_values);
metric_list       = {'Mean'; 'Variance'; 'StdDev'; 'Median'; 'Mode'};
num_metrics       = numel(metric_list);
total_moment_rows = num_sigmas * num_metrics;

m_sigma   = zeros(total_moment_rows, 1);
m_metric  = cell(total_moment_rows, 1);
m_ana     = zeros(total_moment_rows, 1);
m_sim     = zeros(total_moment_rows, 1);
m_abs_err = zeros(total_moment_rows, 1);
m_rel_pct = zeros(total_moment_rows, 1);

g_sigma    = zeros(num_sigmas, 1);
g_N        = repmat(N, num_sigmas, 1);
g_num_bins = zeros(num_sigmas, 1);
g_pdf_rmse = zeros(num_sigmas, 1);
g_pdf_max  = zeros(num_sigmas, 1);
g_pdf_l1   = zeros(num_sigmas, 1);
g_ks_stat  = zeros(num_sigmas, 1);
g_ks_crit  = zeros(num_sigmas, 1);
g_ks_pass  = false(num_sigmas, 1);
g_dkw_eps  = zeros(num_sigmas, 1);

sim_data = repmat(struct( ...
    'sigma', 0, ...
    'x_hi', 0, ...
    'bin_edges', [], ...
    'bin_centers', [], ...
    'pdf_emp', [], ...
    'pdf_res', [], ...
    'x_sub', [], ...
    'F_sub', [], ...
    'cdf_res_sub', [], ...
    'ks_stat', 0, ...
    'ks_crit_95', 0, ...
    'ks_passed', false, ...
    'dkw_eps', 0, ...
    'pdf_rmse', 0, ...
    'pdf_l1_err', 0 ...
), num_sigmas, 1);

% Asymptotic two-sided KS 5% critical value & exact finite-sample DKW 95% bound
ks_crit_95 = 1.358 / sqrt(N);
dkw_eps    = sqrt(log(2 / 0.05) / (2 * N));

if plot_results
    if N > max_ecdf_pts
        idx_ecdf_base = unique(round(linspace(1, N, max_ecdf_pts))).';
    else
        idx_ecdf_base = (1:N).';
    end
end

%% 4. Vectorized Simulation & Analysis Loop
for k = 1:num_sigmas
    sigma = sigma_values(k);

    % Vectorized Inverse-CDF sampling via isolated RandStream
    X = sigma .* sqrt(-2 .* log1p(-rand(stream, N, 1)));

    % Exact sorted ECDF in O(N log N)
    x_sorted = sort(X);
    F_emp    = (1:N).' / N;
    x_hi     = max(5 * sigma, x_sorted(end));

    % Toolbox-free Freedman-Diaconis adaptive binning
    q25     = x_sorted(max(1, round(0.25 * N)));
    q75     = x_sorted(min(N, round(0.75 * N)));
    iqr_val = q75 - q25;

    if iqr_val > 0 && N > 1
        h = 2 * iqr_val * N^(-1/3);
    else
        s_emp = std(X);
        if s_emp > 0 && N > 1
            h = 3.5 * s_emp * N^(-1/3);
        else
            h = x_hi / 30;
        end
    end

    num_bins    = min(max(ceil(x_hi / h), 10), 200);
    bin_edges   = linspace(0, x_hi, num_bins + 1);
    bin_centers = 0.5 * (bin_edges(1:end-1) + bin_edges(2:end));
    pdf_emp     = histcounts(X, bin_edges, 'Normalization', 'pdf');

    % Overflow-safe scaled analytical PDF at bin centers (z = x / sigma)
    z_bins        = bin_centers ./ sigma;
    pdf_true_bins = (z_bins ./ sigma) .* exp(-0.5 .* (z_bins .^ 2));
    pdf_diff      = pdf_emp - pdf_true_bins;

    pdf_rmse    = sqrt(mean(pdf_diff .^ 2));
    pdf_max_err = max(abs(pdf_diff));
    pdf_l1_err  = sum(abs(pdf_diff) .* diff(bin_edges));

    % Exact two-sided KS statistic on all N samples (zero extra O(N) arrays)
    z_samples         = x_sorted ./ sigma;
    F_true_at_samples = -expm1(-0.5 .* (z_samples .^ 2));
    cdf_err_all       = F_emp - F_true_at_samples;
    ks_stat           = max(max(cdf_err_all), -min(cdf_err_all) + (1 / N));
    ks_passed         = ks_stat < ks_crit_95;

    % Complete 5-moment analytical vs. empirical suite
    mean_ana   = sigma * sqrt(pi / 2);
    var_ana    = ((4 - pi) / 2) * (sigma^2);
    std_ana    = sqrt((4 - pi) / 2) * sigma;
    median_ana = sigma * sqrt(2 * log(2));
    mode_ana   = sigma;

    [~, idx_max] = max(pdf_emp);
    mean_sim   = mean(X);
    var_sim    = var(X);
    std_sim    = std(X);
    median_sim = median(X);
    mode_sim   = bin_centers(idx_max);

    ana_vec = [mean_ana; var_ana; std_ana; median_ana; mode_ana];
    sim_vec = [mean_sim; var_sim; std_sim; median_sim; mode_sim];
    abs_vec = abs(sim_vec - ana_vec);
    rel_vec = 100 .* (abs_vec ./ abs(ana_vec));

    row_start = (k - 1) * num_metrics + 1;
    row_end   = k * num_metrics;

    m_sigma(row_start:row_end)   = sigma;
    m_metric(row_start:row_end)  = metric_list;
    m_ana(row_start:row_end)     = ana_vec;
    m_sim(row_start:row_end)     = sim_vec;
    m_abs_err(row_start:row_end) = abs_vec;
    m_rel_pct(row_start:row_end) = rel_vec;

    g_sigma(k)    = sigma;
    g_num_bins(k) = num_bins;
    g_pdf_rmse(k) = pdf_rmse;
    g_pdf_max(k)  = pdf_max_err;
    g_pdf_l1(k)   = pdf_l1_err;
    g_ks_stat(k)  = ks_stat;
    g_ks_crit(k)  = ks_crit_95;
    g_ks_pass(k)  = ks_passed;
    g_dkw_eps(k)  = dkw_eps;

    sim_data(k).sigma      = sigma;
    sim_data(k).x_hi       = x_hi;
    sim_data(k).bin_edges  = bin_edges;
    sim_data(k).pdf_emp    = pdf_emp;
    sim_data(k).ks_stat    = ks_stat;
    sim_data(k).ks_crit_95 = ks_crit_95;
    sim_data(k).ks_passed  = ks_passed;
    sim_data(k).dkw_eps    = dkw_eps;
    sim_data(k).pdf_rmse   = pdf_rmse;
    sim_data(k).pdf_l1_err = pdf_l1_err;

    % Memory optimization: retain downsampled curves (preserving exact KS peak)
    if plot_results
        [~, idx_ks_peak] = max(abs(cdf_err_all));
        idx_ecdf = unique([idx_ecdf_base; idx_ks_peak]);
        sim_data(k).bin_centers = bin_centers;
        sim_data(k).pdf_res     = pdf_diff;
        sim_data(k).x_sub       = x_sorted(idx_ecdf);
        sim_data(k).F_sub       = F_emp(idx_ecdf);
        sim_data(k).cdf_res_sub = cdf_err_all(idx_ecdf);
    else
        sim_data(k).bin_centers = [];
        sim_data(k).pdf_res     = [];
        sim_data(k).x_sub       = [];
        sim_data(k).F_sub       = [];
        sim_data(k).cdf_res_sub = [];
    end
end

%% 5. Build Structured Tables & Stop Compute Timer
moments_table = table( ...
    m_sigma, categorical(cellstr(m_metric), metric_list), m_ana, m_sim, m_abs_err, m_rel_pct, ...
    'VariableNames', {'Sigma', 'Metric', 'Analytical', 'Simulated', 'AbsError', 'RelErrorPct'});

goodness_table = table( ...
    g_sigma, g_N, g_num_bins, g_pdf_rmse, g_pdf_max, g_pdf_l1, ...
    g_ks_stat, g_ks_crit, g_ks_pass, g_dkw_eps, ...
    'VariableNames', {'Sigma', 'N', 'NumBins', 'PDF_RMSE', 'PDF_MaxErr', 'PDF_L1Err', ...
                      'KS_Stat', 'KS_Crit95', 'KS_Passed', 'DKW_Eps95'});

elapsed_sec = toc(t_start);

%% 6. Optional Visualization & Console Summary
if plot_results
    fig = plotRayleighDiagnostics(sim_data, sigma_values, N, M, ks_crit_95);
else
    fig = gobjects(0);
end

if verbose
    fprintf('\n=== Rayleigh Moment Comparison (N = %d, Seed = %u, %.4f s) ===\n', ...
        N, seed_used, elapsed_sec);
    disp(moments_table);

    fprintf('=== Rayleigh Goodness-of-Fit Summary ===\n');
    disp(goodness_table);
end

%% 7. Package Outputs
results = struct( ...
    'MomentsTable',  moments_table, ...
    'GoodnessTable', goodness_table, ...
    'PerSigma',      sim_data);

sim_info = struct( ...
    'Seed',         seed_used, ...
    'Algorithm',    alg_used, ...
    'SigmaValues',  sigma_values, ...
    'NumSamples',   N, ...
    'AllKSPassed',  all(g_ks_pass), ...
    'MaxKS',        max(g_ks_stat), ...
    'ElapsedSec',   elapsed_sec, ...
    'FigureHandle', fig);

end

%% ========================================================================
%  Local Validator Predicates (Non-Throwing, R2016b-R2025b Compatible)
%  ========================================================================
function tf = isValidSigma(x)
tf = isnumeric(x) && ~islogical(x) && ~isempty(x) && isvector(x) && isreal(x) && all(isfinite(x));
if tf
    xd = double(full(x));
    tf = all(isfinite(xd)) && all(xd > 0);
end
end

function tf = isValidNumSamples(x)
tf = isnumeric(x) && ~islogical(x) && isscalar(x) && isreal(x) && isfinite(x);
if tf
    if isinteger(x)
        tf = (x >= 1) && (x <= flintmax);
    else
        xd = double(full(x));
        tf = isfinite(xd) && (xd >= 1) && (xd <= flintmax) && (floor(xd) == xd);
    end
end
end

function tf = isValidSeed(x)
if isnumeric(x) && ~islogical(x) && isempty(x)
    tf = true;
elseif ischar(x) && isrow(x) && strcmpi(x, 'shuffle')
    tf = true;
elseif isstring(x) && isscalar(x) && ~ismissing(x) && strcmpi(char(x), 'shuffle')
    tf = true;
elseif isnumeric(x) && ~islogical(x) && isscalar(x) && isreal(x) && isfinite(x)
    if isinteger(x)
        tf = (x >= 0) && (x <= 4294967295);
    else
        xd = double(full(x));
        tf = isfinite(xd) && (xd >= 0) && (xd <= 4294967295) && (floor(xd) == xd);
    end
else
    tf = false;
end
end

function tf = isValidFlag(x)
if islogical(x) && isscalar(x)
    tf = true;
elseif isnumeric(x) && isscalar(x) && isreal(x) && isfinite(x)
    xd = double(full(x));
    tf = (xd == 0) || (xd == 1);
else
    tf = false;
end
end

%% ========================================================================
%  Local 2x2 Diagnostic Plotting Helper (R2016b-R2025b Compatible)
%  ========================================================================
function fig = plotRayleighDiagnostics(sim_data, sigma_values, N, M, ks_crit_95)
num_sigmas  = numel(sigma_values);
global_x_lo = -0.5 * min(sigma_values);
global_x_hi = max([sim_data.x_hi]);
x_vals      = linspace(global_x_lo, global_x_hi, M).';
mask        = x_vals > 0;
xm          = x_vals(mask);

if num_sigmas == 1
    sim_colors = [0.20, 0.50, 0.82];
    ana_colors = [0.85, 0.15, 0.15];
else
    sim_colors = lines(num_sigmas);
    ana_colors = sim_colors * 0.65;
end

fig = figure('Name', sprintf('Rayleigh Distribution Diagnostics (N = %d)', N), ...
             'Color', 'w', 'Position', [80, 60, 1180, 800]);

% --- Top-Left: PDF Comparison ---
ax1 = subplot(2, 2, 1, 'Parent', fig);
hold(ax1, 'on');
for k = 1:num_sigmas
    sigma = sim_data(k).sigma;
    zm    = xm ./ sigma;
    pdf_analytical = zeros(size(x_vals));
    pdf_analytical(mask) = (zm ./ sigma) .* exp(-0.5 .* (zm .^ 2));

    histogram(ax1, 'BinEdges', sim_data(k).bin_edges, 'BinCounts', sim_data(k).pdf_emp, ...
              'FaceColor', sim_colors(k, :), 'FaceAlpha', 0.40, 'EdgeColor', 'none', ...
              'DisplayName', sprintf('Simulated PDF (\\sigma=%.2g)', sigma));
    plot(ax1, x_vals, pdf_analytical, '-', 'Color', ana_colors(k, :), 'LineWidth', 2, ...
         'DisplayName', sprintf('Analytical PDF (\\sigma=%.2g)', sigma));
end
hold(ax1, 'off');
grid(ax1, 'on');
xlim(ax1, [global_x_lo, global_x_hi]);
xlabel(ax1, 'x');
ylabel(ax1, 'f_X(x)');
if num_sigmas == 1
    title(ax1, sprintf('PDF Comparison (\\sigma=%.2g, N=%d | RMSE=%.4f, L_1=%.4f)', ...
          sigma_values(1), N, sim_data(1).pdf_rmse, sim_data(1).pdf_l1_err));
else
    title(ax1, sprintf('PDF Comparison (N=%d)', N));
end
legend(ax1, 'Location', 'northeast');

% --- Top-Right: CDF Comparison with DKW 95% Band ---
ax2 = subplot(2, 2, 2, 'Parent', fig);
hold(ax2, 'on');
for k = 1:num_sigmas
    sigma = sim_data(k).sigma;
    zm    = xm ./ sigma;
    cdf_analytical = zeros(size(x_vals));
    cdf_analytical(mask) = -expm1(-0.5 .* (zm .^ 2));

    x_sub = sim_data(k).x_sub;
    F_sub = sim_data(k).F_sub;

    x_dkw = [0; x_sub; global_x_hi];
    F_dkw = [0; F_sub; 1];
    F_lo  = max(0, F_dkw - sim_data(k).dkw_eps);
    F_hi  = min(1, F_dkw + sim_data(k).dkw_eps);

    fill(ax2, [x_dkw; flipud(x_dkw)], [F_lo; flipud(F_hi)], ...
         sim_colors(k, :), 'FaceAlpha', 0.16, 'EdgeColor', 'none', ...
         'DisplayName', sprintf('DKW 95%% Band (\\sigma=%.2g)', sigma));

    x_ecdf_plot = [global_x_lo; x_sub; global_x_hi];
    F_ecdf_plot = [0; F_sub; 1];

    stairs(ax2, x_ecdf_plot, F_ecdf_plot, '-', 'Color', sim_colors(k, :), 'LineWidth', 1.6, ...
           'DisplayName', sprintf('Empirical CDF (\\sigma=%.2g)', sigma));
    plot(ax2, x_vals, cdf_analytical, '--', 'Color', ana_colors(k, :), 'LineWidth', 1.8, ...
         'DisplayName', sprintf('Analytical CDF (\\sigma=%.2g)', sigma));
end
hold(ax2, 'off');
grid(ax2, 'on');
xlim(ax2, [global_x_lo, global_x_hi]);
ylim(ax2, [-0.02, 1.02]);
xlabel(ax2, 'x');
ylabel(ax2, 'F_X(x)');
if num_sigmas == 1
    if sim_data(1).ks_passed
        ks_status = 'PASS';
    else
        ks_status = 'FAIL';
    end
    title(ax2, sprintf('CDF Comparison (KS=%.4f vs %.4f [%s])', ...
          sim_data(1).ks_stat, sim_data(1).ks_crit_95, ks_status));
else
    title(ax2, sprintf('CDF Comparison (N=%d)', N));
end
legend(ax2, 'Location', 'southeast');

% --- Bottom-Left: PDF Pointwise Residual ---
ax3 = subplot(2, 2, 3, 'Parent', fig);
hold(ax3, 'on');
plot(ax3, [0, global_x_hi], [0, 0], 'k--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
for k = 1:num_sigmas
    plot(ax3, sim_data(k).bin_centers, sim_data(k).pdf_res, '-o', ...
         'Color', sim_colors(k, :), 'LineWidth', 1.2, 'MarkerSize', 3.5, ...
         'DisplayName', sprintf('\\sigma=%.2g (RMSE=%.4f)', ...
         sim_data(k).sigma, sim_data(k).pdf_rmse));
end
hold(ax3, 'off');
grid(ax3, 'on');
xlim(ax3, [0, global_x_hi]);
xlabel(ax3, 'x (bin centers)');
ylabel(ax3, 'f_{emp}(x) - f_X(x)');
title(ax3, 'PDF Pointwise Residual');
legend(ax3, 'Location', 'northeast');

% --- Bottom-Right: CDF Pointwise Residual with +/- KS Critical Thresholds ---
ax4 = subplot(2, 2, 4, 'Parent', fig);
hold(ax4, 'on');
plot(ax4, [0, global_x_hi], [0, 0], 'k:', 'LineWidth', 1.0, 'HandleVisibility', 'off');
plot(ax4, [0, global_x_hi], [ks_crit_95, ks_crit_95], 'r--', 'LineWidth', 1.4, ...
     'DisplayName', sprintf('\\pmKS_{crit,95} (\\pm%.4f)', ks_crit_95));
plot(ax4, [0, global_x_hi], [-ks_crit_95, -ks_crit_95], 'r--', 'LineWidth', 1.4, ...
     'HandleVisibility', 'off');

max_abs_res = ks_crit_95;
for k = 1:num_sigmas
    res_k = sim_data(k).cdf_res_sub;
    max_abs_res = max(max_abs_res, max(abs(res_k)));
    plot(ax4, sim_data(k).x_sub, res_k, '-', 'Color', sim_colors(k, :), 'LineWidth', 1.3, ...
         'DisplayName', sprintf('\\sigma=%.2g (KS=%.4f)', ...
         sim_data(k).sigma, sim_data(k).ks_stat));
end
hold(ax4, 'off');
grid(ax4, 'on');
xlim(ax4, [0, global_x_hi]);
y_pad = 1.25 * max_abs_res;
ylim(ax4, [-y_pad, y_pad]);
xlabel(ax4, 'x');
ylabel(ax4, 'F_{emp}(x) - F_X(x)');
title(ax4, 'CDF Pointwise Residual vs. KS 5% Critical Threshold');
legend(ax4, 'Location', 'northeast');
end

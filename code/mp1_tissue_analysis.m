%% Mini-Project 1: Volume Analysis and Tissue Classification on CT Slices
% Course: Biomedical Signal Processing
% Dataset: 78 BMP CT slices in "Mini-Project 1 and 2 Data"

clear; clc; close all;

folder = 'Mini-Project 1 and 2 Data';
nSlices = 78;

%% 1. Load 78 BMP slices in order into a 3D volume
V = zeros(0, 0, nSlices);
for k = 1:nSlices
    fname = fullfile(folder, sprintf('Slice.%05d.bmp', k));
    img = imread(fname);
    if size(img, 3) > 1, img = rgb2gray(img); end
    if k == 1
        V = zeros(size(img, 1), size(img, 2), nSlices);
    end
    V(:, :, k) = double(img);
end
[H, W, D] = size(V);
fprintf('=== 1. VOLUME LOADED ===\n');
fprintf('Volume size: %d x %d x %d\n', H, W, D);
fprintf('Global min: %.2f, max: %.2f, mean: %.2f, std: %.2f\n\n', ...
    min(V(:)), max(V(:)), mean(V(:)), std(V(:)));

%% 2. Robust intensity standardization to [0,1] using 1st-99th percentile
p = prctile(V(:), [1 99]);
Vn = (V - p(1)) / (p(2) - p(1));
Vn(Vn < 0) = 0;  Vn(Vn > 1) = 1;
fprintf('=== 2. STANDARDIZATION ===\n');
fprintf('1st percentile: %.2f, 99th percentile: %.2f\n', p(1), p(2));
fprintf('After standardization: min=%.3f, max=%.3f, mean=%.3f\n\n', ...
    min(Vn(:)), max(Vn(:)), mean(Vn(:)));

%% 3. Volume histogram and smoothed density
nBins = 100;
edges = linspace(0, 1, nBins + 1);
centers = (edges(1:end-1) + edges(2:end)) / 2;
counts = histcounts(Vn(:), edges);

sample = Vn(1:50:end);
[kde_y, kde_x] = ksdensity(sample, linspace(0, 1, 200));

figure('Color','w');
subplot(2,1,1);
bar(centers, counts / sum(counts), 1, 'FaceColor', [0.3 0.5 0.8]);
xlabel('Standardized intensity'); ylabel('Probability');
title('Volume histogram (100 bins)'); grid on;
subplot(2,1,2);
plot(kde_x, kde_y, 'r', 'LineWidth', 1.5);
xlabel('Standardized intensity'); ylabel('Density');
title('Smoothed density (kernel density estimate)'); grid on;

%% 4. Gaussian Mixture Models for K = 2..4 with model selection
X = Vn(1:20:end);  X = X(:);
gm = cell(1, 4);  AIC = zeros(1, 4);  BIC = zeros(1, 4);
fprintf('=== 4. GMM MODEL SELECTION ===\n');
fprintf('    K       AIC         BIC\n');
opts = statset('MaxIter', 300);
rng(1);
for K = 2:4
    gm{K} = fitgmdist(X, K, 'Options', opts, 'Replicates', 3, ...
                            'RegularizationValue', 1e-6);
    AIC(K) = gm{K}.AIC;
    BIC(K) = gm{K}.BIC;
    fprintf('    %d  %12.2f  %12.2f\n', K, AIC(K), BIC(K));
end
[~, Kbic] = min(BIC(2:4));  Kbest = Kbic + 1;
fprintf('Selected K (minimum BIC) = %d\n', Kbest);

figure('Color','w');
plot(kde_x, kde_y, 'k', 'LineWidth', 1.5); hold on;
colors = lines(Kbest);
total_pdf = zeros(size(kde_x));
for c = 1:Kbest
    mu = gm{Kbest}.mu(c);
    sig = sqrt(gm{Kbest}.Sigma(:,:,c));
    w = gm{Kbest}.ComponentProportion(c);
    comp = w * normpdf(kde_x, mu, sig);
    total_pdf = total_pdf + comp;
    plot(kde_x, comp, '--', 'Color', colors(c,:), 'LineWidth', 1.2);
end
plot(kde_x, total_pdf, 'r', 'LineWidth', 1.5);
xlabel('Standardized intensity'); ylabel('Density');
title(sprintf('KDE and fitted GMM (K = %d)', Kbest));
legend(['KDE', arrayfun(@(c) sprintf('Component %d', c), 1:Kbest, 'UniformOutput', false), {'GMM sum'}]);
grid on;

%% 5. Multi-level Otsu thresholds with L = K - 1
L = Kbest - 1;
otsu_th = multithresh(Vn, L);
fprintf('\n=== 5. OTSU THRESHOLDS ===\n');
fprintf('Multi-level Otsu with L = %d: %s\n', L, mat2str(round(otsu_th, 4)));

%% 6. Label all voxels with GMM and Otsu; report voxel counts and percentages
gmm_labels = reshape(cluster(gm{Kbest}, Vn(:)), size(Vn));
mu = gm{Kbest}.mu;
[~, order] = sort(mu);
rank = zeros(Kbest, 1);
for i = 1:Kbest, rank(order(i)) = i; end
gmm_labels = reshape(rank(gmm_labels(:)), size(Vn));
otsu_labels = imquantize(Vn, otsu_th);

totalVox = numel(Vn);
fprintf('\n=== 6. CLASS COUNTS ===\n');
fprintf('Class   GMM voxels   GMM %%    Otsu voxels  Otsu %%\n');
for c = 1:Kbest
    gc = sum(gmm_labels(:) == c);
    oc = sum(otsu_labels(:) == c);
    fprintf('  %d   %10d   %6.2f    %10d   %6.2f\n', ...
        c, gc, 100*gc/totalVox, oc, 100*oc/totalVox);
end

%% 7. Visualize a mid-slice with GMM vs Otsu labels side by side
midIdx = round(D / 2);
figure('Color','w');
subplot(1,3,1); imagesc(Vn(:,:,midIdx)); axis image off; colormap(gca,'gray');
title(sprintf('Standardized slice %d', midIdx));
subplot(1,3,2); imagesc(gmm_labels(:,:,midIdx)); axis image off;
colormap(gca, parula(Kbest)); colorbar;
title(sprintf('GMM labels (K = %d)', Kbest));
subplot(1,3,3); imagesc(otsu_labels(:,:,midIdx)); axis image off;
colormap(gca, parula(Kbest)); colorbar;
title(sprintf('Otsu labels (L = %d)', L));

%% 8. Slice-wise entropy plot
slice_ent = zeros(1, D);
for k = 1:D
    slice_ent(k) = entropy(uint8(Vn(:,:,k) * 255));
end
mean_ent = mean(slice_ent);  std_ent = std(slice_ent);
outlier_lo = find(slice_ent < mean_ent - 2*std_ent);
outlier_hi = find(slice_ent > mean_ent + 2*std_ent);

figure('Color','w');
plot(1:D, slice_ent, 'b-o', 'LineWidth', 1.2); hold on;
yline(mean_ent, 'k--', 'mean');
yline(mean_ent + 2*std_ent, 'r--', '+2 SD');
yline(mean_ent - 2*std_ent, 'r--', '-2 SD');
xlabel('Slice index'); ylabel('Shannon entropy');
title('Slice-wise entropy'); grid on;

fprintf('\n=== 7. SLICE ENTROPY ===\n');
fprintf('Mean entropy: %.3f, SD: %.3f\n', mean_ent, std_ent);
fprintf('Low-entropy slices (below mean - 2 SD): %s\n', mat2str(outlier_lo));
fprintf('High-entropy slices (above mean + 2 SD): %s\n', mat2str(outlier_hi));

%% 9. Save all figures as PNG and zip
figs = findobj('Type', 'figure');
if ~isfolder('figures_mp1'), mkdir('figures_mp1'); end
for i = 1:numel(figs)
    try, theme(figs(i), 'light'); catch, end
    exportgraphics(figs(i), fullfile('figures_mp1', ...
        sprintf('Figure_%d.png', figs(i).Number)), 'Resolution', 200);
end
zip('figures_mp1.zip', 'figures_mp1');
disp('All MP1 figures saved in figures_mp1.zip');

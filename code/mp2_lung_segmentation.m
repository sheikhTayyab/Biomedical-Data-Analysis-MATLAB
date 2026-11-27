%% Mini-Project 2: Threshold-based Lung Segmentation on CT Slices
% Dataset: 78 BMP CT slices in "Mini-Project 1 and 2 Data"

clear; clc; close all;

folder = 'Mini-Project 1 and 2 Data';
nSlices = 78;

%% 1. Load 78 BMP slices and standardize to [0,1]
V = [];
for k = 1:nSlices
    img = imread(fullfile(folder, sprintf('Slice.%05d.bmp', k)));
    if size(img, 3) > 1, img = rgb2gray(img); end
    if k == 1, V = zeros([size(img) nSlices]); end
    V(:, :, k) = double(img);
end
[H, W, D] = size(V);
p = prctile(V(:), [1 99]);
Vn = (V - p(1)) / (p(2) - p(1));
Vn(Vn < 0) = 0;  Vn(Vn > 1) = 1;
fprintf('=== 1. VOLUME ===\n');
fprintf('Size: %d x %d x %d, standardized via [%g, %g]\n\n', H, W, D, p(1), p(2));

figure('Color','w');
histogram(Vn(:), 100, 'Normalization', 'probability', 'FaceColor', [0.3 0.5 0.8]);
xlabel('Standardized intensity'); ylabel('Probability');
title('Volume histogram of standardized intensities'); grid on;

%% 2. Pick thresholds
otsu_thr   = graythresh(Vn);
mean_thr   = mean(Vn(:));
median_thr = median(Vn(:));
manual_thr = 0.30;
fprintf('=== 2. THRESHOLDS ===\n');
fprintf('Manual: %.4f | Otsu: %.4f | Mean: %.4f | Median: %.4f\n\n', ...
    manual_thr, otsu_thr, mean_thr, median_thr);

methods = {'Manual','Otsu','Mean','Median'};
thresholds = [manual_thr, otsu_thr, mean_thr, median_thr];

%% 3. Build masks
masks = cell(1, 4);
for m = 1:4
    masks{m} = segmentLungs(Vn, thresholds(m));
end

%% 4. Per-slice lung area and total volume
areas = zeros(D, 4);
for k = 1:D
    for m = 1:4
        areas(k, m) = sum(sum(masks{m}(:, :, k)));
    end
end
totVol = sum(areas, 1);
cvVol  = std(areas, 0, 1) ./ mean(areas, 1);
fprintf('=== 3. LUNG VOLUME (voxel count) ===\n');
for m = 1:4
    fprintf('  %-7s: total %d voxels, CV %.3f\n', methods{m}, totVol(m), cvVol(m));
end

figure('Color','w');
plot(1:D, areas, 'LineWidth', 1.3);
xlabel('Slice index'); ylabel('Lung area (voxels)');
title('Per-slice lung area per method'); legend(methods); grid on;

%% 5. Pairwise Dice and Jaccard
nM = 4;
Dice = ones(nM);  Jacc = ones(nM);
for i = 1:nM
    for j = i+1:nM
        d = zeros(1, D);  jc = zeros(1, D);
        for k = 1:D
            A = masks{i}(:,:,k);  B = masks{j}(:,:,k);
            inter = sum(sum(A & B));
            uni   = sum(sum(A | B));
            sA = sum(A(:));  sB = sum(B(:));
            if sA + sB > 0, d(k)  = 2*inter / (sA + sB);  else, d(k)  = 1; end
            if uni > 0,     jc(k) = inter / uni;          else, jc(k) = 1; end
        end
        Dice(i, j) = mean(d);  Dice(j, i) = Dice(i, j);
        Jacc(i, j) = mean(jc); Jacc(j, i) = Jacc(i, j);
    end
end
fprintf('\n=== 4. INTER-METHOD AGREEMENT (mean Dice) ===\n');
fprintf('           ');  fprintf('%9s ', methods{:});  fprintf('\n');
for i = 1:nM
    fprintf('  %-7s: ', methods{i});
    fprintf('%9.3f ', Dice(i, :));
    fprintf('\n');
end

figure('Color','w');
subplot(1,2,1); imagesc(Dice); clim([0 1]); colorbar;
xticks(1:4); xticklabels(methods); yticks(1:4); yticklabels(methods);
title('Mean Dice between methods'); axis image;
subplot(1,2,2); imagesc(Jacc); clim([0 1]); colorbar;
xticks(1:4); xticklabels(methods); yticks(1:4); yticklabels(methods);
title('Mean Jaccard between methods'); axis image;

%% 6. Shape compactness
med_compact = zeros(1, 4);
for m = 1:4
    comp_vals = [];
    for k = 1:D
        s = masks{m}(:, :, k);
        if ~any(s(:)), continue; end
        stats = regionprops(s, 'Area', 'Perimeter');
        for r = 1:numel(stats)
            if stats(r).Area > 0 && stats(r).Perimeter > 0
                comp_vals(end+1) = stats(r).Perimeter^2 / (4*pi*stats(r).Area); %#ok<AGROW>
            end
        end
    end
    if isempty(comp_vals), med_compact(m) = NaN;
    else, med_compact(m) = median(comp_vals); end
end
fprintf('\n=== 5. SHAPE COMPACTNESS (median; 1.0 = perfect disk) ===\n');
for m = 1:4
    fprintf('  %-7s: %.3f\n', methods{m}, med_compact(m));
end

%% 7. Slice-to-slice continuity
continuity = zeros(1, 4);
for m = 1:4
    jc = zeros(1, D-1);
    for k = 1:D-1
        A = masks{m}(:, :, k);  B = masks{m}(:, :, k+1);
        inter = sum(sum(A & B));  uni = sum(sum(A | B));
        if uni > 0, jc(k) = inter / uni; else, jc(k) = 1; end
    end
    continuity(m) = mean(jc);
end
fprintf('\n=== 6. SLICE-TO-SLICE CONTINUITY (mean Jaccard) ===\n');
for m = 1:4
    fprintf('  %-7s: %.3f\n', methods{m}, continuity(m));
end

%% 8. Visualize mid-slice overlays for all methods
midIdx = round(D / 2);
figure('Color','w');
for m = 1:4
    subplot(2, 2, m);
    imshow(Vn(:, :, midIdx), []); hold on;
    boundary = bwperim(masks{m}(:, :, midIdx));
    [by, bx] = find(boundary);
    plot(bx, by, 'r.', 'MarkerSize', 3);
    title(sprintf('%s (slice %d)', methods{m}, midIdx));
end
sgtitle('Mid-slice overlays per method');

%% 9. Sensitivity analysis: perturb each threshold by +/- 5 %
fprintf('\n=== 7. SENSITIVITY ANALYSIS (+/- 5%% threshold) ===\n');
fprintf('Method    Vol(-5%%)   Vol(0)    Vol(+5%%)   dVol-%%  dVol+%%   Dice-   Dice+\n');
sens_vol  = zeros(4, 3);
sens_dice = zeros(4, 2);

for m = 1:4
    base = masks{m};
    sens_vol(m, 2) = sum(base(:));

    mask_m = segmentLungs(Vn, thresholds(m) * 0.95);
    sens_vol(m, 1) = sum(mask_m(:));
    d_slices = zeros(1, D);
    for k = 1:D
        A = base(:,:,k);  B = mask_m(:,:,k);
        inter = sum(sum(A & B));  sA = sum(A(:)); sB = sum(B(:));
        if sA + sB > 0, d_slices(k) = 2*inter/(sA+sB); else, d_slices(k) = 1; end
    end
    sens_dice(m, 1) = mean(d_slices);

    mask_p = segmentLungs(Vn, thresholds(m) * 1.05);
    sens_vol(m, 3) = sum(mask_p(:));
    d_slices = zeros(1, D);
    for k = 1:D
        A = base(:,:,k);  B = mask_p(:,:,k);
        inter = sum(sum(A & B));  sA = sum(A(:)); sB = sum(B(:));
        if sA + sB > 0, d_slices(k) = 2*inter/(sA+sB); else, d_slices(k) = 1; end
    end
    sens_dice(m, 2) = mean(d_slices);

    fprintf('  %-7s %10d %10d %10d  %5.1f   %5.1f   %.3f  %.3f\n', ...
        methods{m}, sens_vol(m,1), sens_vol(m,2), sens_vol(m,3), ...
        100*(sens_vol(m,1)-sens_vol(m,2))/sens_vol(m,2), ...
        100*(sens_vol(m,3)-sens_vol(m,2))/sens_vol(m,2), ...
        sens_dice(m,1), sens_dice(m,2));
end

figure('Color','w');
subplot(1,2,1);
bar([(sens_vol(:,1)-sens_vol(:,2))./sens_vol(:,2) ...
     (sens_vol(:,3)-sens_vol(:,2))./sens_vol(:,2)] * 100);
xticklabels(methods); ylabel('% change in total volume');
title('Volume sensitivity (+/- 5% threshold)');
legend('-5%','+5%'); grid on;
subplot(1,2,2);
bar(sens_dice);
xticklabels(methods); ylabel('Mean Dice vs baseline');
ylim([0 1]); title('Dice sensitivity (+/- 5% threshold)');
legend('-5%','+5%'); grid on;

%% 10. Save figures
figs = findobj('Type','figure');
if ~isfolder('figures_mp2'), mkdir('figures_mp2'); end
for i = 1:numel(figs)
    try, theme(figs(i),'light'); catch, end
    exportgraphics(figs(i), sprintf('figures_mp2/Figure_%d.png', figs(i).Number), 'Resolution', 200);
end
zip('figures_mp2.zip','figures_mp2');
disp('All MP2 figures saved in figures_mp2.zip');

%% Local function: segmentation pipeline
function mask = segmentLungs(Vn, thr)
[H, W, D] = size(Vn);
mask = false(H, W, D);
seOpen = strel('disk', 3);
for k = 1:D
    slc = Vn(:, :, k) < thr;
    slc = imopen(slc, seOpen);
    slc = imfill(slc, 'holes');
    slc = bwareaopen(slc, 200);
    slc = imclearborder(slc);
    cc = bwconncomp(slc);
    if cc.NumObjects > 2
        sz = cellfun(@numel, cc.PixelIdxList);
        [~, order] = sort(sz, 'descend');
        keep = false(size(slc));
        for i = 1:2, keep(cc.PixelIdxList{order(i)}) = true; end
        slc = keep;
    end
    mask(:, :, k) = slc;
end
mask = medfilt3(mask, [1 1 3]);
end

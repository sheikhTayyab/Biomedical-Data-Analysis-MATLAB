%% Mini-Project 5: Advanced Cortex Mesh Analysis
% Data:   brainmesh.obj in "Mini-Project 5 Data"
% Helper: ingOBJRead.m (provided)

clear; clc; close all;

%% 1. Load mesh and keep only the largest connected component
[V, F] = ingOBJRead('Mini-Project 5 Data/brainmesh.obj');
fprintf('Raw mesh: %d vertices, %d faces\n', size(V,1), size(F,1));

Eall = [F(:,[1 2]); F(:,[2 3]); F(:,[1 3])];
G0 = graph(Eall(:,1), Eall(:,2), [], size(V,1));
cc = conncomp(G0);
sizes = accumarray(cc(:), 1);
[~, bigComp] = max(sizes);
keep = (cc == bigComp)';
newIdx = zeros(size(V,1), 1);
newIdx(keep) = 1:sum(keep);
V = V(keep, :);
F = newIdx(F);
F = F(all(F > 0, 2), :);
fprintf('After cleaning: %d vertices, %d faces\n\n', size(V,1), size(F,1));

V = V - mean(V, 1);
scaleFac = max(vecnorm(V, 2, 2));
V = V / scaleFac;
nV = size(V, 1);  nF = size(F, 1);

TR = triangulation(F, V);
N = vertexNormal(TR);

fprintf('=== 1. MESH ===\n');
fprintf('Vertices: %d, Faces: %d\n', nV, nF);
fprintf('Centred at origin, scaled to unit radius\n\n');

camView = [-45, 25];  lightPos = [1 1 1];

%% 2. Baseline uniform rendering
figure('Color','w');
patch('Faces', F, 'Vertices', V, 'FaceColor', [0.85 0.80 0.75], ...
      'EdgeColor', 'none', 'FaceLighting', 'gouraud');
axis equal off; view(camView); camlight(lightPos(1), lightPos(2));
title('Baseline uniform rendering');

%% 3. Coordinate-based color maps (Z, X, Y)
labels = {'Z','X','Y'};
for a = 1:3
    figure('Color','w');
    patch('Faces', F, 'Vertices', V, 'FaceVertexCData', V(:, a), ...
          'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'gouraud');
    axis equal off; view(camView); camlight(lightPos(1), lightPos(2));
    colorbar; colormap('parula');
    title(sprintf('Coloring by %s coordinate', labels{a}));
end

%% 4. PCA coloring
[~, score, lat] = pca(V);
figure('Color','w');
patch('Faces', F, 'Vertices', V, 'FaceVertexCData', score(:, 1), ...
      'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'gouraud');
axis equal off; view(camView); camlight(lightPos(1), lightPos(2));
colorbar; colormap('parula');
title('Coloring by PC1');
fprintf('=== 2. PCA ===\n');
fprintf('Explained variance (PC1 PC2 PC3): %.1f%%, %.1f%%, %.1f%%\n\n', 100*lat/sum(lat));

%% 5. Mean curvature via cotangent Laplacian
[L, A] = cotLaplacian(V, F);
A(A < 1e-12) = 1e-12;
Hvec = (L * V) ./ (2 * A);
Hmag = sqrt(sum(Hvec .^ 2, 2));
Hsigned = sum(Hvec .* N, 2);
Hclip = max(min(Hsigned, quantile(Hsigned, 0.98)), quantile(Hsigned, 0.02));

figure('Color','w');
patch('Faces', F, 'Vertices', V, 'FaceVertexCData', Hclip, ...
      'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'gouraud');
axis equal off; view(camView); camlight(lightPos(1), lightPos(2));
colorbar; colormap('turbo');
title('Mean curvature (clipped to 2-98 percentile)');

figure('Color','w');
patch('Faces', F, 'Vertices', V, 'FaceVertexCData', sign(Hsigned), ...
      'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'gouraud');
axis equal off; view(camView); camlight(lightPos(1), lightPos(2));
colormap([0.2 0.3 0.7; 0.9 0.8 0.5]);
title('Thresholded curvature: sulci (blue) vs gyri (warm)');
fprintf('=== 3. CURVATURE ===\n');
fprintf('Mean |H|: %.4f, median: %.4f, 5-95 range: [%.4f, %.4f]\n\n', ...
    mean(Hmag), median(Hmag), quantile(Hmag, 0.05), quantile(Hmag, 0.95));

%% 6. Geodesic distance from vertex with max Z
[~, seed] = max(V(:, 3));
G = meshGraph(V, F);
d = distances(G, seed);
figure('Color','w');
patch('Faces', F, 'Vertices', V, 'FaceVertexCData', d(:), ...
      'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'gouraud');
axis equal off; view(camView); camlight(lightPos(1), lightPos(2));
colorbar; colormap('parula');
hold on;
plot3(V(seed,1), V(seed,2), V(seed,3), 'r.', 'MarkerSize', 25);
title(sprintf('Geodesic distance from seed vertex %d (max Z)', seed));
fprintf('=== 4. GEODESIC ===\n');
fprintf('Seed vertex: %d (max Z = %.3f)\n', seed, V(seed,3));
fprintf('Geodesic distance: min %.3f, max %.3f, mean %.3f\n\n', min(d), max(d), mean(d));

rings = quantile(d(d < inf), [0.25 0.5 0.75]);
figure('Color','w');
patch('Faces', F, 'Vertices', V, 'FaceVertexCData', d(:), ...
      'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'gouraud');
axis equal off; view(camView); camlight(lightPos(1), lightPos(2));
colormap('parula'); hold on;
ring_colors = {'r','g','m'};
for r = 1:3
    idx = find(abs(d - rings(r)) < 0.02);
    if ~isempty(idx)
        plot3(V(idx,1), V(idx,2), V(idx,3), '.', 'Color', ring_colors{r}, 'MarkerSize', 10);
    end
end
title('Iso-distance rings (25%, 50%, 75% quantiles)');

%% 7. Laplace-Beltrami eigenfunctions
k = 10;
M = sparse(1:nV, 1:nV, A, nV, nV);
opts.tol = 1e-5; opts.maxit = 500;
sigma = 1e-6;
[Phi, Dvals] = eigs(L, M, k, sigma, opts);
eigvals = diag(Dvals);
[eigvals, idx] = sort(eigvals);
Phi = Phi(:, idx);
fprintf('=== 5. LAPLACE-BELTRAMI ===\n');
fprintf('First 10 eigenvalues:\n');
fprintf('  %.4f\n', eigvals);

figure('Color','w');
for i = 1:3
    subplot(1, 3, i);
    patch('Faces', F, 'Vertices', V, 'FaceVertexCData', Phi(:, i+1), ...
          'FaceColor', 'interp', 'EdgeColor', 'none', 'FaceLighting', 'gouraud');
    axis equal off; view(camView); camlight(lightPos(1), lightPos(2));
    colormap('parula');
    title(sprintf('Eigenfunction %d (lambda = %.3f)', i+1, eigvals(i+1)));
end
sgtitle('First three non-constant Laplace-Beltrami eigenfunctions');

%% 8. Mesh quality
E1 = V(F(:,2),:) - V(F(:,1),:);
E2 = V(F(:,3),:) - V(F(:,2),:);
E3 = V(F(:,1),:) - V(F(:,3),:);
L1 = vecnorm(E1, 2, 2); L2 = vecnorm(E2, 2, 2); L3 = vecnorm(E3, 2, 2);
maxE = max([L1 L2 L3], [], 2);
minE = min([L1 L2 L3], [], 2);
ar = maxE ./ minE;

figure('Color','w');
histogram(ar, 60, 'FaceColor', [0.3 0.5 0.8]);
xlabel('Aspect ratio (longest / shortest edge)');
ylabel('Triangle count');
title(sprintf('Triangle aspect-ratio (median %.2f, 95th pct %.2f)', ...
    median(ar), quantile(ar, 0.95)));
grid on;

Eall = sort([F(:,[1 2]); F(:,[2 3]); F(:,[1 3])], 2);
E = unique(Eall, 'rows');
nE = size(E, 1);
euler = nV - nE + nF;
genus = (2 - euler) / 2;

fprintf('\n=== 6. MESH QUALITY ===\n');
fprintf('Triangle aspect ratio: median %.3f, 95th pct %.3f, max %.3f\n', ...
    median(ar), quantile(ar, 0.95), max(ar));
fprintf('V = %d, E = %d, F = %d\n', nV, nE, nF);
fprintf('Euler characteristic chi = V - E + F = %d\n', euler);
fprintf('Genus = %d\n\n', genus);

%% 9. Save figures
figs = findobj('Type','figure');
if ~isfolder('figures_mp5'), mkdir('figures_mp5'); end
for i = 1:numel(figs)
    try, theme(figs(i),'light'); catch, end
    drawnow; pause(2);
    exportgraphics(figs(i), sprintf('figures_mp5/Figure_%d.png', figs(i).Number), 'Resolution', 200);
end
zip('figures_mp5.zip','figures_mp5');
disp('All MP5 figures saved in figures_mp5.zip');

%% Local functions
function [L, A] = cotLaplacian(V, F)
nV = size(V, 1);
i1 = F(:,1); i2 = F(:,2); i3 = F(:,3);
v12 = V(i2,:) - V(i1,:);
v23 = V(i3,:) - V(i2,:);
v31 = V(i1,:) - V(i3,:);
cot1 = cotAngle(-v31, v12);
cot2 = cotAngle(-v12, v23);
cot3 = cotAngle(-v23, v31);
I = [i2; i3; i3; i1; i1; i2];
J = [i3; i2; i1; i3; i2; i1];
S = 0.5 * [cot1; cot1; cot2; cot2; cot3; cot3];
W = sparse(I, J, S, nV, nV);
d = sum(W, 2);
L = sparse(1:nV, 1:nV, d, nV, nV) - W;
faceA = 0.5 * vecnorm(cross(v12, -v31, 2), 2, 2);
A = accumarray([i1; i2; i3], [faceA; faceA; faceA] / 3, [nV, 1]);
end

function c = cotAngle(a, b)
dotab = sum(a .* b, 2);
crsab = vecnorm(cross(a, b, 2), 2, 2);
crsab(crsab < 1e-12) = 1e-12;
c = dotab ./ crsab;
end

function G = meshGraph(V, F)
Eall = [F(:,[1 2]); F(:,[2 3]); F(:,[1 3])];
Eall = unique(sort(Eall, 2), 'rows');
w = vecnorm(V(Eall(:,1), :) - V(Eall(:,2), :), 2, 2);
G = graph(Eall(:,1), Eall(:,2), w, size(V,1));
end

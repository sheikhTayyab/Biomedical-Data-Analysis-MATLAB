%% Mini-Projects 3 and 4: Multichannel EEG Signal Analysis
% Autistic vs Control recordings
%
% Course:  Biomedical Signal Processing
% Dataset: EEG_Autistic.txt and EEG_Control.txt (129 channels x 500 samples)
% Note:    No sampling rate is provided with the dataset. A rate of 250 Hz
%          is assumed, which is a common choice for 129-channel EEG systems.
%          This gives a recording length of 2 seconds per subject.
%
% The script covers both Mini-Project 3 (noise metrics, spectral comparison,
% similarity, filtering impact) and Mini-Project 4 (energy and power, Parseval
% check, temporal stability).

clear; clc; close all;

fs = 250;                                 % sampling rate (assumed)
A  = readmatrix('EEG_Autistic.txt')';     % channels x time
C  = readmatrix('EEG_Control.txt')';

%% 1. Load and basic quality control
N = size(A, 2);
fprintf('Channels: %d, samples: %d (%.1f s at %d Hz)\n', size(A, 1), N, N/fs, fs);
fprintf('NaNs: autistic %d, control %d\n', sum(isnan(A(:))), sum(isnan(C(:))));
A = fillmissing(A, 'linear', 2);
C = fillmissing(C, 'linear', 2);
flat = std(A, 0, 2) == 0 | std(C, 0, 2) == 0;    % channel 129 is all zeros
fprintf('Flat channels removed: %s\n', num2str(find(flat)'));
A(flat, :) = [];  C(flat, :) = [];
ch = 1:size(A, 1);

%% 2. Preprocessing: detrend, 0.5-45 Hz band-pass, 50 Hz notch
[b , a ] = butter(2, [0.5 45] / (fs/2), 'bandpass');
[bN, aN] = butter(2, [49 51]  / (fs/2), 'stop');
Ad = detrend(A')';   Cd = detrend(C')';                            % detrended only
Ap = filtfilt(bN, aN, filtfilt(b, a, Ad'))';                       % preprocessed
Cp = filtfilt(bN, aN, filtfilt(b, a, Cd'))';

% Flag weak (near-flat) and very high-power channels
pA = mean(Ap.^2, 2);  pC = mean(Cp.^2, 2);
fprintf('Weak channels (below 5%% of median power): autistic [%s], control [%s]\n', ...
    num2str(find(pA < 0.05 * median(pA))'), num2str(find(pC < 0.05 * median(pC))'));
fprintf('High channels (above 3x median power): autistic [%s], control [%s]\n\n', ...
    num2str(find(pA > 3 * median(pA))'), num2str(find(pC > 3 * median(pC))'));

%% ===== MINI-PROJECT 3 =====
% 3. Noise metrics per channel
MA = noiseMetrics(Ad, Ap, fs);
MC = noiseMetrics(Cd, Cp, fs);
names = {'RMS', 'MAD', 'Line-noise ratio', 'High-freq ratio', ...
         'Baseline-wander ratio', 'Robust SNR'};
figure('Color', 'w');
for i = 1:6
    subplot(3, 2, i); bar(ch, [MA(:, i) MC(:, i)], 1); title(names{i}); grid on;
end
legend('Autistic', 'Control');
for i = 1:6
    [~, ia] = max(MA(:, i));  [~, ic] = max(MC(:, i));
    fprintf('%-22s highest channel: autistic %d, control %d | mean: %.3f vs %.3f\n', ...
        names{i}, ia, ic, mean(MA(:, i)), mean(MC(:, i)));
end
[~, ia] = min(MA(:, 6));  [~, ic] = min(MC(:, 6));
fprintf('Lowest robust SNR channel: autistic %d, control %d\n', ia, ic);

% 4. Spectral comparison (Welch PSD and band power)
[PA, f] = pwelch(Ap', hamming(fs), fs/2, 1024, fs);
[PC, ~] = pwelch(Cp', hamming(fs), fs/2, 1024, fs);
bands     = [0.5 4; 4 8; 8 13; 13 30; 30 45];
bandNames = {'Delta', 'Theta', 'Alpha', 'Beta', 'Low-gamma'};
for k = 1:5
    absA(:, k) = bandpower(PA, f, bands(k, :), 'psd')';
    absC(:, k) = bandpower(PC, f, bands(k, :), 'psd')';
end
relA = absA ./ bandpower(PA, f, [0.5 45], 'psd')';
relC = absC ./ bandpower(PC, f, [0.5 45], 'psd')';
fprintf('\nMean absolute band power (autistic vs control):\n');
for k = 1:5
    fprintf('  %-10s %.2f vs %.2f | relative %.3f vs %.3f\n', bandNames{k}, ...
        mean(absA(:, k)), mean(absC(:, k)), mean(relA(:, k)), mean(relC(:, k)));
end

figure('Color', 'w');
subplot(2, 2, [1 2]); semilogy(f, mean(PA, 2), 'b', f, mean(PC, 2), 'r'); xlim([0 50]);
xlabel('Hz'); ylabel('PSD'); title('Average PSD'); legend('Autistic', 'Control'); grid on;
subplot(2, 2, 3); bar([mean(absA)' mean(absC)']); xticklabels(bandNames);
title('Absolute band power'); grid on;
subplot(2, 2, 4); bar([mean(relA)' mean(relC)']); xticklabels(bandNames);
title('Relative band power'); grid on;

figure('Color', 'w');
subplot(2, 1, 1); imagesc(ch, 1:5, (absA - absC)'); yticks(1:5); yticklabels(bandNames); colorbar;
title('Absolute band power difference (Autistic - Control)'); xlabel('Channel');
subplot(2, 1, 2); imagesc(ch, 1:5, (relA - relC)'); yticks(1:5); yticklabels(bandNames); colorbar;
title('Relative band power difference (Autistic - Control)'); xlabel('Channel');

% 5. Similarity: Pearson correlation and alpha coherence per channel
for i = ch
    r = corrcoef(Ap(i, :), Cp(i, :));  R(i) = r(1, 2);
    [Cxy, fc] = mscohere(Ap(i, :), Cp(i, :), hamming(128), 64, 256, fs);
    coh(i) = mean(Cxy(fc >= 8 & fc <= 13));
end
figure('Color', 'w');
subplot(2, 1, 1); bar(ch, R); title('Pearson correlation per channel'); grid on;
subplot(2, 1, 2); bar(ch, coh); ylim([0 1]);
title('Alpha-band coherence (8-13 Hz)'); xlabel('Channel'); grid on;
fprintf('\nMean correlation %.3f (range %.3f to %.3f), mean alpha coherence %.3f (max %.3f)\n', ...
    mean(R), min(R), max(R), mean(coh), max(coh));

% 6. Filtering impact study: median filter sizes 3, 5, 7
% Robust SNR is left out because it uses a size-5 median filter itself, so it
% becomes infinite on signals that are already median filtered.
alpha = f >= 8 & f <= 13;
for s = 1:2
    if s == 1, X = Ap; P0 = PA; lab = 'Autistic';
    else,      X = Cp; P0 = PC; lab = 'Control';
    end
    base  = mean(noiseMetrics(X, X, fs));
    peak0 = max(mean(P0(alpha, :), 2));
    fprintf('\n%s: %% change vs unfiltered (RMS, MAD, HF ratio, alpha peak)\n', lab);
    for k = [3 5 7]
        Xk = medfilt1(X, k, [], 2);
        Mk = mean(noiseMetrics(Xk, Xk, fs));
        Pk = pwelch(Xk', hamming(fs), fs/2, 1024, fs);
        chg = 100 * ([Mk([1 2 4]) max(mean(Pk(alpha, :), 2))] - ...
                     [base([1 2 4]) peak0]) ./ [base([1 2 4]) peak0];
        fprintf('  k = %d: %s\n', k, mat2str(round(chg, 1)));
    end
end
t = (0:N-1) / fs;
figure('Color', 'w'); plot(t, Ap(10, :), 'k', 'LineWidth', 1.5); hold on;
for k = [3 5 7], plot(t, medfilt1(Ap(10, :), k)); end
xlim([0 1]); xlabel('Time (s)'); title('Channel 10 before and after median filtering');
legend('Unfiltered', 'k=3', 'k=5', 'k=7'); grid on;

%% ===== MINI-PROJECT 4 =====
% 7. Energy and power per channel
EA = sum(Ap.^2, 2);   PwA = mean(Ap.^2, 2);
EC = sum(Cp.^2, 2);   PwC = mean(Cp.^2, 2);
zA = (PwA - mean(PwA)) / std(PwA);       % z-scored power
zC = (PwC - mean(PwC)) / std(PwC);
[~, iA] = sort(PwA, 'descend');  [~, iC] = sort(PwC, 'descend');
fprintf('\nAverage power: autistic %.2f, control %.2f\n', mean(PwA), mean(PwC));
fprintf('Top 5 power channels: autistic [%s], control [%s]\n', ...
    num2str(iA(1:5)'), num2str(iC(1:5)'));
fprintf('Channels where control power > autistic: %.0f%%\n', 100 * mean(PwC > PwA));

figure('Color', 'w');
subplot(2, 1, 1); bar(ch, EA); title('Energy - Autistic'); grid on;
subplot(2, 1, 2); bar(ch, PwA); title('Average power - Autistic'); xlabel('Channel'); grid on;

figure('Color', 'w');
subplot(2, 1, 1); bar(ch, EC, 'FaceColor', 'r'); title('Energy - Control'); grid on;
subplot(2, 1, 2); bar(ch, PwC, 'FaceColor', 'r'); title('Average power - Control'); xlabel('Channel'); grid on;

figure('Color', 'w');
subplot(3, 1, 1); bar(ch, [EA EC], 1); title('Energy: Autistic vs Control');
legend('Autistic', 'Control'); grid on;
subplot(3, 1, 2); bar(ch, [PwA PwC], 1); title('Average power: Autistic vs Control'); grid on;
subplot(3, 1, 3); bar(ch, [zA zC], 1); title('Z-scored power'); xlabel('Channel'); grid on;

% 8. Parseval check
PsA  = bandpower(PA, f, [0.5 45], 'psd')';
PsC  = bandpower(PC, f, [0.5 45], 'psd')';
errA = 100 * abs(PwA - PsA) ./ PwA;
errC = 100 * abs(PwC - PsC) ./ PwC;
fprintf('Parseval (Welch 0.5-45 Hz): mean abs error %.2f / %.2f, mean rel error %.1f%% / %.1f%%\n', ...
    mean(abs(PwA - PsA)), mean(abs(PwC - PsC)), mean(errA), mean(errC));
[PrA, fr] = periodogram(Ap', rectwin(N), N, fs);
[PrC, ~ ] = periodogram(Cp', rectwin(N), N, fs);
fprintf('Parseval (plain periodogram, full band): rel error %.3f%% / %.3f%%\n', ...
    mean(100 * abs(PwA - sum(PrA)' * (fr(2) - fr(1))) ./ PwA), ...
    mean(100 * abs(PwC - sum(PrC)' * (fr(2) - fr(1))) ./ PwC));
figure('Color', 'w'); bar(ch, [errA errC], 1); title('Parseval relative error (%)');
xlabel('Channel'); legend('Autistic', 'Control'); grid on;

% 9. Stability across 5 windows
nW = 5;  L = floor(N / nW);
wA = squeeze(mean(reshape(Ap(:, 1:nW*L).^2, numel(ch), L, nW), 2));
wC = squeeze(mean(reshape(Cp(:, 1:nW*L).^2, numel(ch), L, nW), 2));
cvA = std(wA, 0, 2) ./ mean(wA, 2);
cvC = std(wC, 0, 2) ./ mean(wC, 2);
[~, sA] = sort(cvA, 'descend');  [~, sC] = sort(cvC, 'descend');
figure('Color', 'w');
errorbar(ch - 0.2, mean(wA, 2), std(wA, 0, 2), 'bo'); hold on;
errorbar(ch + 0.2, mean(wC, 2), std(wC, 0, 2), 'rs');
title('Power across 5 windows (mean \pm SD)'); xlabel('Channel');
legend('Autistic', 'Control'); grid on;
fprintf('Mean coefficient of variation: autistic %.2f, control %.2f\n', mean(cvA), mean(cvC));
fprintf('Least stable channels: autistic [%s], control [%s]\n', ...
    num2str(sA(1:5)'), num2str(sC(1:5)'));

%% Save all figures as PNG files in a folder, and zip the folder
figs = findobj('Type', 'figure');
if ~isfolder('figures'), mkdir('figures'); end
for i = 1:numel(figs)
    try
        theme(figs(i), 'light');
    catch
    end
    exportgraphics(figs(i), ...
        fullfile('figures', sprintf('Figure_%d.png', figs(i).Number)), ...
        'Resolution', 200);
end
zip('figures.zip', 'figures');
disp('All figures saved in figures.zip');

%% Local function: noise metrics per channel
function M = noiseMetrics(Xraw, X, fs)
% Columns: RMS, MAD, line-noise ratio, high-frequency ratio,
%          baseline-wander ratio, robust SNR proxy.
bp  = @(Y, f1, f2) bandpower(Y', fs, [f1 f2])';
tot = bp(X, 1, 45);
M = [rms(X, 2), ...
     median(abs(X - median(X, 2)), 2), ...
     bp(Xraw, 49, 51) ./ bp(Xraw, 1, 45), ...
     bp(X,    30, 45) ./ tot, ...
     bp(Xraw, 0.1, 0.5) ./ bp(Xraw, 0.1, 45), ...
     tot ./ var(X - medfilt1(X, 5, [], 2), 0, 2)];
end

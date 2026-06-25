function [S, F, T] = spectrogram_vital(x, fs, band)
%SPECTROGRAM_VITAL  生命体征信号的短时傅里叶变换
%
%   [S, F, T] = spectrogram_vital(x, fs, band)
%
%   输入:
%     x    - 信号 [N,1]
%     fs   - 采样率
%     band - 关注频段 [f_low f_high](用于设置窗长)
%
%   输出:
%     S - 幅度谱 [nf, nt]
%     F - 频率轴
%     T - 时间轴
%
%   说明:窗长按关注频段最低频率的 ~4 个周期设置,
%        保证频率分辨率足够分辨呼吸/心率。

    N = numel(x);
    if nargin < 3 || isempty(band)
        band = [0.1 2.0];
    end
    % 窗长 = 4 / 最低频率
    winLen = max(8, round(4 / band(1)));
    winLen = min(winLen, N);
    noverlap = round(winLen * 0.75);
    win = hanning(winLen);
    nfft = max(256, 2^nextpow2(winLen*4));

    % 手动 STFT(Octave signal 包未实现 spectrogram,用滑窗 FFT 替代,
    % 兼容 MATLAB/Octave)
    x = x(:);
    step = winLen - noverlap;
    nseg = max(1, floor((N - winLen) / step) + 1);
    nhalf = floor(nfft/2) + 1;
    S = zeros(nhalf, nseg);
    for s = 1:nseg
        i0 = (s-1)*step + 1;
        seg = x(i0:i0+winLen-1);
        if numel(seg) < winLen
            seg = [seg; zeros(winLen-numel(seg),1)];
        end
        Xs = fft(seg .* win, nfft);
        S(:, s) = abs(Xs(1:nhalf));
    end
    F = fs * (0:nhalf-1) / nfft;
    T = (winLen/2 + (0:nseg-1)*step) / fs;
end

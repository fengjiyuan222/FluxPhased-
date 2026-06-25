function [rate, info] = detect_heart_rate(phase, fs, varargin)
%DETECT_HEART_RATE  心率估计(可选进阶功能)
%
%   [rate, info] = detect_heart_rate(phase, fs)
%   [rate, info] = detect_heart_rate(phase, fs, 'band', [0.8 2.0], ...
%                                     'respRate', [], 'minConf', 0.4)
%
%   输入:
%     phase - 慢时间相位/位移 [N,1]
%     fs    - 采样率(Hz)
%     可选:
%       'band'      - 心率频段,默认 [0.8 2.0] (48~120 次/分)
%       'respRate'  - 已知呼吸频率;提供则做谐波消除
%       'minConf'   - 最低置信度
%
%   输出:
%     rate - 心率,无法估计返回 NaN
%     info - 结构体(rateHz, rateBPM, confidence, spectrum, freqAxis, isApnea)
%
%   难点:
%     1. 心搏位移 ~0.5mm,远小于呼吸 5mm,SNR 低
%     2. 呼吸的二次/三次谐波常落入心率带,造成误检
%     解决:已知呼吸频率时,在频域挖除呼吸谐波 2f,3f 后再找峰
%     实际产品中常结合自适应滤波/VMD 分解,本练习给出基线实现。

    opts = struct('band', [0.8 2.0], 'respRate', [], 'minConf', 0.4);
    opts = parse_kv(opts, varargin{:});

    N = numel(phase);
    x = phase(:) - mean(phase(:));

    try
        xf = vital_bandpass(x, fs, opts.band);
    catch
        xf = x;
    end

    nfft = 2^nextpow2(max(N, 512));
    win = hanning(N);
    Xf = fft(xf .* win, nfft);
    Xh = Xf(1:floor(nfft/2)+1);
    Xh(2:end) = 2*Xh(2:end);
    mag = abs(Xh);
    faxis = fs * (0:floor(nfft/2)) / nfft;

    % 谐波消除:挖除呼吸 2/3 次谐波邻域
    if ~isempty(opts.respRate) && isfinite(opts.respRate) && opts.respRate > 0
        for h = [2 3]
            fh = h * opts.respRate;
            notch = abs(faxis - fh) < 0.05;
            mag(notch) = 0;
        end
    end

    % 在心率带内找峰
    in_band = faxis >= opts.band(1) & faxis <= opts.band(2);
    mag_band = mag; mag_band(~in_band) = 0;
    [pk, idx] = max(mag_band);
    rate = faxis(idx);
    avg = mean(mag(in_band)) + eps;
    conf = (pk - avg) / (pk + eps);

    isApnea = conf < opts.minConf || ~isfinite(rate) || rate <= 0;
    if isApnea
        rate = NaN;
    end

    info = struct();
    info.rateHz = rate;
    info.rateBPM = rate * 60;
    info.confidence = conf;
    info.spectrum = mag;
    info.freqAxis = faxis;
    info.isApnea = isApnea;
    info.band = opts.band;
end


function s = parse_kv(s, varargin)
    k = 1;
    while k <= numel(varargin)
        if isfield(s, varargin{k})
            s.(varargin{k}) = varargin{k+1};
            k = k + 2;
        else
            error('未知参数: %s', varargin{k});
        end
    end
end

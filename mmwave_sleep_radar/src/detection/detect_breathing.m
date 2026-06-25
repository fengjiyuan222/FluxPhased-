function [rate, info] = detect_breathing(phase, fs, varargin)
%DETECT_BREATHING  呼吸频率估计
%
%   [rate, info] = detect_breathing(phase, fs)
%   [rate, info] = detect_breathing(phase, fs, 'band', [0.13 0.50], ...
%                                   'method', 'auto', 'minConf', 0.5)
%
%   输入:
%     phase - 慢时间相位或位移序列 [N,1](rad 或 m)
%     fs    - 采样率(Hz),通常 = 帧率
%     可选:
%       'band'      - 呼吸频段,默认 [0.13 0.50] (8~30 次/分)
%       'method'    - 估计方法:'auto'(默认,综合FFT+自相关)
%                     'fft' / 'autocorr'
%       'minConf'   - 最低置信度,低于此判定为呼吸暂停/无法估计
%
%   输出:
%     rate - 呼吸频率(Hz);无法估计返回 NaN
%     info - 结构体:
%       .rateHz    呼吸频率
%       .rateBPM   次/分
%       .method    实际使用的方法
%       .confidence 置信度 [0,1]
%       .spectrum  频谱 [Nf_half,1]
%       .freqAxis  频率轴
%       .autocorr  自相关曲线
%       .lagAxis   滞后轴
%       .isApnea   是否判定呼吸暂停
%       .filtered  滤波后信号
%
%   算法:
%     FFT 法:带通后做 FFT,在呼吸带内找峰值频率
%     自相关法:自相关第一峰位置 -> 周期 -> 频率
%     auto:两者均算,若结果一致(误差<10%)置信度高;
%          不一致则取 FFT 结果但降低置信度
%     置信度低 -> 判定呼吸暂停(可用于睡眠呼吸暂停检测)

    opts = struct('band', [0.13 0.50], 'method', 'auto', 'minConf', 0.5);
    opts = parse_kv(opts, varargin{:});

    N = numel(phase);
    x = phase(:) - mean(phase(:));

    % 带通滤波(零相位,避免相位畸变)
    try
        xf = vital_bandpass(x, fs, opts.band);
    catch
        xf = x;
    end

    % ---- FFT 法 ----
    nfft = 2^nextpow2(max(N, 256));
    win = hanning(N);
    Xf = fft(xf .* win, nfft);
    Xh = Xf(1:floor(nfft/2)+1);
    Xh(2:end) = 2*Xh(2:end);
    mag = abs(Xh);
    faxis = fs * (0:floor(nfft/2)) / nfft;

    % 在呼吸带内找峰
    in_band = faxis >= opts.band(1) & faxis <= opts.band(2);
    mag_band = mag; mag_band(~in_band) = 0;
    [pk_fft, idx_fft] = max(mag_band);
    rate_fft = faxis(idx_fft);

    % FFT 置信度:峰值显著性,用中位数估计带内本底(抗谱泄漏)
    %   谱泄漏会使峰值邻域若干 bin 仍较高,拉高 mean 本底;
    %   median 不受少数大值影响,更接近真实噪声本底。
    avg_band = median(mag(in_band));
    conf_fft = (pk_fft - avg_band) / (pk_fft + eps);

    % ---- 自相关法 ----
    [ac, lags] = xcorr_method(xf);
    lagAxis = lags / fs;
    % 找零滞后后第一个显著峰(周期)
    zero_idx = find(lags == 0, 1);
    ac_pos = ac(zero_idx:end);
    lag_pos = lagAxis(zero_idx:end);
    % 仅在合理周期内找峰(呼吸周期 2~8s -> 1/0.5~1/0.13)
    valid = lag_pos >= 1/opts.band(2) & lag_pos <= 1/opts.band(1);
    if any(valid)
        ac_valid = ac_pos;
        ac_valid(~valid) = -inf;
        [pk_ac, rel] = max(ac_valid);
        % rel 已是 ac_pos/lag_pos 中的下标,直接取对应 lag
        % (原写法 lag_pos(find(valid,1)+rel-1) 多加了首有效 bin 偏移,周期算错)
        rate_ac = 1 / lag_pos(rel);
        % 自相关置信度:峰值/零点值
        conf_ac = pk_ac / (ac(zero_idx) + eps);
    else
        rate_ac = NaN; conf_ac = 0;
    end

    % ---- 综合判定 ----
    switch lower(opts.method)
        case "fft"
            rate = rate_fft; conf = conf_fft; method = 'fft';
        case "autocorr"
            rate = rate_ac; conf = conf_ac; method = 'autocorr';
        otherwise  % auto
            method = 'auto';
            if ~isnan(rate_ac) && abs(rate_fft - rate_ac)/max(rate_fft,eps) < 0.1
                % 两者一致,置信度高
                rate = (rate_fft + rate_ac) / 2;
                conf = min(1, max(conf_fft, conf_ac) * 1.2);
            else
                rate = rate_fft;
                conf = conf_fft * 0.7;   % 不一致,降置信
            end
    end

    isApnea = conf < opts.minConf || ~isfinite(rate) || rate <= 0;
    if isApnea
        rate = NaN;
    end

    info = struct();
    info.rateHz = rate;
    info.rateBPM = rate * 60;
    info.method = method;
    info.confidence = conf;
    info.spectrum = mag;
    info.freqAxis = faxis;
    info.autocorr = ac;
    info.lagAxis = lagAxis;
    info.isApnea = isApnea;
    info.filtered = xf;
    info.band = opts.band;
end


function [ac, lags] = xcorr_method(x)
%XCORR_METHOD  归一化自相关
    N = numel(x);
    xc = xcorr(x, 'coeff');
    lags = -(N-1):(N-1);
    ac = xc;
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

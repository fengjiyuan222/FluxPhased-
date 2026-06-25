function [y, d] = vital_bandpass(x, fs, band, varargin)
%VITAL_BANDPASS  生命体征带通滤波(Butterworth IIR)
%
%   [y, d] = vital_bandpass(x, fs, band)
%   [y, d] = vital_bandpass(x, fs, band, 'order', 4, 'zeroPhase', true)
%
%   输入:
%     x    - 输入信号(相位或位移序列)[N,1] 或 [N,M]
%     fs   - 采样率,睡眠监测通常 = 帧率(20Hz)
%     band - [f_low, f_high] 带通范围
%     可选:
%       'order'    - 滤波器阶数,默认 4
%       'zeroPhase' - 是否零相位(filtfilt),默认 true
%
%   输出:
%     y - 滤波后信号
%     d - 滤波器系数结构体 .b, .a, .band, .fs
%
%   典型用法:
%     呼吸: vital_bandpass(phase, 20, [0.13 0.50])
%     心率: vital_bandpass(phase, 20, [0.80 2.00])

    opts = struct('order', 4, 'zeroPhase', true);
    k = 1;
    while k <= numel(varargin)
        opts.(varargin{k}) = varargin{k+1};
        k = k + 2;
    end

    % 归一化截止(Nyquist = fs/2)
    Wn = band / (fs/2);
    if any(Wn <= 0) || any(Wn >= 1)
        error('带通范围 %.3f~%.3f 超出 (0, fs/2=%.1f)', band, fs/2);
    end
    [b, a] = butter(opts.order, Wn, 'bandpass');
    d = struct('b', b, 'a', a, 'band', band, 'fs', fs);

    if opts.zeroPhase
        y = filtfilt(b, a, x);
    else
        y = filter(b, a, x);
    end
end

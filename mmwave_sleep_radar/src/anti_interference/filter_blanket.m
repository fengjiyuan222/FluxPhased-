function [cleanPhase, info] = filter_blanket(phase, fs, varargin)
%FILTER_BLANKET  被子扰动抑制(频谱梳状滤波 + 周期性增强)
%
%   [cleanPhase, info] = filter_blanket(phase, fs)
%   [cleanPhase, info] = filter_blanket(phase, fs, 'respBand', [0.13 0.50], ...
%                                        'blanketBand', [0.5 1.2], 'method', 'comb')
%
%   输入:
%     phase - 慢时间位移/相位 [N,1]
%     fs    - 采样率
%     可选:
%       'respBand'    - 呼吸带,默认 [0.13 0.50]
%       'blanketBand' - 被子扰动带,默认 [0.5 1.2]
%       'method'      - 'comb'(梳状滤波,默认) / 'wiener'(谱减)
%
%   输出:
%     cleanPhase - 抑制被子后的呼吸信号
%     info - 结构体:
%       .blanketIndex  被子扰动指数 [0,1],>0.3 判定存在被子扰动
%       .hasBlanket    是否检测到被子扰动
%       .respRate      估计的呼吸频率
%       .mask          频谱增益掩膜
%       .freqAxis      频率轴
%
%   原理:
%     被子扰动:频率 0.5~1.2Hz,准周期,宽带,与呼吸谐波部分重叠
%     呼吸:频率 0.13~0.5Hz,窄带、强周期
%     策略:
%       1. comb(梳状滤波):估计呼吸频率,保留 f_resp 及谐波窄带,
%          抑制其余频谱 -> 提取干净呼吸
%       2. wiener(谱减):用平滑谱估计信号/噪声比,构造维纳增益
%     被子指数 = 被子带能量 / 呼吸带能量,用于判定干扰强度

    opts = struct('respBand', [0.13 0.50], 'blanketBand', [0.5 1.2], ...
                  'method', 'comb');
    opts = parse_kv(opts, varargin{:});

    x = phase(:) - mean(phase(:));
    N = numel(x);

    % 估计呼吸频率
    [respRate, binfo] = detect_breathing(x, fs, 'band', opts.respBand, 'minConf', 0);
    if isnan(respRate) || respRate <= 0
        respRate = (opts.respBand(1)+opts.respBand(2))/2;   % 退化用中值
    end

    % 频谱
    nfft = 2^nextpow2(max(N, 256));
    win = hanning(N);
    X = fft(x .* win, nfft);
    faxis = fs * (0:nfft-1) / nfft;
    mag = abs(X);

    % 被子指数
    in_blanket = faxis >= opts.blanketBand(1) & faxis <= opts.blanketBand(2);
    in_resp = faxis >= opts.respBand(1) & faxis <= opts.respBand(2);
    E_blanket = sum(mag(in_blanket).^2);
    E_resp = sum(mag(in_resp).^2);
    blanketIndex = E_blanket / (E_resp + eps);
    blanketIndex = min(1, blanketIndex / 3);   % 归一化到 [0,1]
    hasBlanket = blanketIndex > 0.3;

    % ---- 构造增益掩膜 ----
    mask = zeros(size(mag));
    switch lower(opts.method)
        case "comb"
            % 梳状:保留呼吸基频及 2、3 次谐波窄带
            bw = 0.03;   % 每个梳齿半宽
            for h = 1:3
                fh = h * respRate;
                if fh > fs/2; break; end
                mask = mask + exp(-((faxis - fh)/bw).^2);
            end
            mask = min(mask, 1);
            % 同时抑制被子带
            mask(in_blanket) = mask(in_blanket) * (1 - blanketIndex*0.7);
        case "wiener"
            % 维纳:增益 = |X|^2 / (|X|^2 + noise_floor^2)
            noise_floor = medfilt1(mag, 31) + eps;
            mask = mag.^2 ./ (mag.^2 + noise_floor.^2);
            mask(in_blanket) = mask(in_blanket) * (1 - blanketIndex*0.7);
        otherwise
            error('未知 method: %s', opts.method);
    end
    % 直流置零
    mask(1) = 0;

    % 应用掩膜并反变换
    Y = X .* mask;
    cleanPhase = real(ifft(Y, nfft));
    cleanPhase = cleanPhase(1:N);
    cleanPhase = cleanPhase - mean(cleanPhase);

    info = struct();
    info.blanketIndex = blanketIndex;
    info.hasBlanket = hasBlanket;
    info.respRate = respRate;
    info.mask = mask;
    info.freqAxis = faxis;
    info.method = opts.method;
    info.rawSpectrum = mag;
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

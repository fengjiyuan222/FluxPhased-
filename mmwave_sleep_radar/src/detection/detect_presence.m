function [present, info] = detect_presence(dc, P, varargin)
%DETECT_PRESENCE  人体存在检测(静态人体)
%
%   [present, info] = detect_presence(dc, P)
%   [present, info] = detect_presence(dc, P, 'thresh', 0.02, 'rangeMin', 0.3, 'rangeMax', 3.0)
%
%   输入:
%     dc - 数据立方体 [Ns,Nc,Nf,Nv]
%     P  - 参数
%     可选:
%       'thresh'    - 生命能量阈值(归一化),默认 P.algo.presenceThresh
%       'rangeMin'  - 搜索距离下限,默认 0.3m
%       'rangeMax'  - 搜索距离上限,默认 3.0m(卧室典型)
%       'respBand'  - 呼吸频段,默认 P.algo.respBand
%
%   输出:
%     present - 是否存在人体(布尔)
%     info    - 结构体:
%       .rangeBin    目标距离 bin
%       .range       目标距离
%       .vitalEnergy 各 bin 的生命能量谱 [Ns,1]
%       .rangeAxis   距离轴
%       .thresh      使用的阈值
%
%   原理:
%     1. 逐距离 bin 提取慢时间复信号,去直流(静态杂波)
%     2. 在呼吸频段带通滤波,计算能量 -> "生命能量"
%     3. 静态杂波(墙/床)能量低,呼吸人体能量高
%     4. 最大生命能量超阈值 -> 人体存在
%     区别于幅度峰值法:纯静态杂波幅度高但生命能量低,
%     本法可避免将强静态反射误判为人体。

    opts = struct('thresh', P.algo.presenceThresh, ...
                  'rangeMin', 0.3, 'rangeMax', 3.0, ...
                  'respBand', P.algo.respBand);
    opts = parse_kv(opts, varargin{:});

    Ns = P.adc.Nsamples;
    Nf = size(dc, 3);
    Nv = size(dc, 4);
    fr = P.adc.frameRate;

    % Range-FFT
    win = hanning(Ns);
    X = fft(dc .* win, [], 1);      % [Ns,Nc,Nf,Nv]

    % 搜索距离范围
    binMin = max(1, floor(opts.rangeMin / P.rangeRes) + 1);
    binMax = min(Ns, ceil(opts.rangeMax / P.rangeRes) + 1);

    vitalEnergy = zeros(Ns, 1);
    for b = binMin:binMax
        % 目标 bin 慢时间复信号,跨 chirp+通道积累
        z = squeeze(mean(X(b, :, :, :), [2 4]));   % [Nf,1]
        z = z - mean(z);                            % 去直流杂波
        % 呼吸带通 + 能量
        try
            y = vital_bandpass(z, fr, opts.respBand);
        catch
            y = z;   % 带通失败(数据过短)则用原信号
        end
        vitalEnergy(b) = sum(abs(y).^2);
    end
    % 归一化(除以最大值)
    ve = vitalEnergy;
    if max(ve(binMin:binMax)) > 0
        ve = ve / max(ve(binMin:binMax));
    end

    [pk, rangeBin] = max(ve(binMin:binMax));
    rangeBin = rangeBin + binMin - 1;
    present = pk >= opts.thresh;

    info = struct();
    info.rangeBin = rangeBin;
    info.range = (rangeBin-1) * P.rangeRes;
    info.vitalEnergy = ve;
    info.rangeAxis = (0:Ns-1) * P.rangeRes;
    info.thresh = opts.thresh;
    info.searchRange = [opts.rangeMin opts.rangeMax];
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

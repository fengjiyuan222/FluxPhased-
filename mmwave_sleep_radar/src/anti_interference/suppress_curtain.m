function [humanBin, info] = suppress_curtain(dc, P, varargin)
%SUPPRESS_CURTAIN  窗帘摆动干扰抑制(基于生命体征一致性选 bin)
%
%   [humanBin, info] = suppress_curtain(dc, P)
%   [humanBin, info] = suppress_curtain(dc, P, 'rangeMin', 0.3, 'rangeMax', 3.5)
%
%   输入:
%     dc - 数据立方体
%     P  - 参数
%     可选:
%       'rangeMin','rangeMax' - 搜索范围
%       'maxDisp'  - 人体位移上限,超过则判为干扰,默认 0.015 (1.5cm)
%       'minConf'  - 呼吸置信度下限,默认 0.4
%
%   输出:
%     humanBin - 判定人体所在距离 bin
%     info - 结构体:
%       .candidates  候选 bin 列表(rangeBin, range, dispAmp, conf, rate)
%       .score        每个 bin 的综合评分 [Ns,1]
%       .rangeAxis
%       .reason       选定该 bin 的理由字符串
%
%   干扰特征对比:
%     人体呼吸: 位移 ~5mm, 频率 0.13~0.5Hz, 高周期性(高置信度)
%     窗帘摆动: 位移 ~5~20cm(远大于人体), 频率 0.3~0.8Hz,
%               周期性中等但位移越界
%     静态杂波: 位移 ~0, 低置信度
%   策略:
%     1. 逐 bin 提取位移、呼吸频率、置信度
%     2. 排除位移超过 maxDisp 的 bin(疑似窗帘)
%     3. 在剩余 bin 中选置信度最高者
%     4. 综合评分 = 置信度 * (位移在人体范围内的隶属度)

    opts = struct('rangeMin', 0.3, 'rangeMax', 3.5, ...
                  'maxDisp', 0.015, 'minConf', 0.4);
    opts = parse_kv(opts, varargin{:});

    Ns = P.adc.Nsamples;
    fr = P.adc.frameRate;

    binMin = max(1, floor(opts.rangeMin / P.rangeRes) + 1);
    binMax = min(Ns, ceil(opts.rangeMax / P.rangeRes) + 1);

    % --- 各 bin 生命能量(呼吸带能量),用作评分权重 ---
    % 仅靠"置信度*位移隶属度"评分,会被噪声 bin 的"巧合尖峰"欺骗
    % (噪声 bin 绝对能量低但归一化置信度可能偏高)。引入归一化生命
    % 能量作为权重,压低噪声 bin 的评分,提升真实人体 bin。
    win = hanning(Ns);
    X = fft(dc .* win, [], 1);
    vitalEnergy = zeros(Ns,1);
    for b = binMin:binMax
        z = squeeze(mean(X(b,:,:,:), [2 4]));   % [Nf,1]
        z = z - mean(z);
        try; y = vital_bandpass(z, fr, P.algo.respBand); catch; y = z; end
        vitalEnergy(b) = sum(abs(y).^2);
    end
    vitalEnergyNorm = zeros(Ns,1);
    if max(vitalEnergy(binMin:binMax)) > 0
        vitalEnergyNorm(binMin:binMax) = vitalEnergy(binMin:binMax) / max(vitalEnergy(binMin:binMax));
    end

    score = zeros(Ns,1);
    candidates = struct('rangeBin',{},'range',{},'dispAmp',{}, ...
                        'conf',{},'rate',{},'reject',{},'reason',{});
    ci = 0;

    for b = binMin:binMax
        try
            [~, disp] = extract_phase(dc, P, 'range', (b-1)*P.rangeRes, ...
                                      'channel', 'auto', 'clutter', 'mean');
        catch
            continue;
        end
        dispAmp = std(disp);
        [rate, binfo] = detect_breathing(disp, fr, 'minConf', 0.0);
        conf = binfo.confidence;

        reject = false; reason = '';
        if dispAmp > opts.maxDisp
            reject = true; reason = '位移过大(疑似窗帘/大幅运动)';
        elseif conf < opts.minConf
            reject = true; reason = '呼吸置信度低(疑似噪声/静态)';
        elseif binfo.isApnea
            % 呼吸暂停也算人体(置信度低但非干扰)
            reason = '疑似呼吸暂停';
        else
            reason = '正常呼吸';
        end

        % 评分:位移隶属度(钟形,峰值在 4mm) * 置信度 * 归一化生命能量
        % 生命能量权重压低噪声 bin(绝对能量低但归一化置信度可能偏高)
        if reject
            sc = 0;
        else
            disp_mem = exp(-((dispAmp - 4e-3)/3e-3)^2);  % 4mm 最佳
            sc = conf * disp_mem * vitalEnergyNorm(b);
            if binfo.isApnea
                sc = sc * 0.5;   % 暂停降权但仍考虑
            end
        end
        score(b) = sc;

        ci = ci + 1;
        candidates(ci).rangeBin = b;
        candidates(ci).range = (b-1)*P.rangeRes;
        candidates(ci).dispAmp = dispAmp;
        candidates(ci).conf = conf;
        candidates(ci).rate = rate;
        candidates(ci).reject = reject;
        candidates(ci).reason = reason;
    end

    [bestScore, humanBin_rel] = max(score(binMin:binMax));
    humanBin = humanBin_rel + binMin - 1;

    info = struct();
    info.candidates = candidates;
    info.score = score;
    info.rangeAxis = (0:Ns-1)*P.rangeRes;
    idx = find([candidates.rangeBin]==humanBin,1);
    if ~isempty(idx)
        info.reason = sprintf('bin%d @ %.2fm: %s (位移%.1fmm, 置信度%.2f, 评分%.3f)', ...
            humanBin, (humanBin-1)*P.rangeRes, candidates(idx).reason, ...
            candidates(idx).dispAmp*1e3, candidates(idx).conf, bestScore);
    else
        info.reason = '未找到合格 bin';
    end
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

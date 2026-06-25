function [phase, disp, info] = extract_phase(dc, P, varargin)
%EXTRACT_PHASE  从目标距离 bin 提取慢时间相位(生命体征核心)
%
%   [phase, disp, info] = extract_phase(dc, P)
%   [phase, disp, info] = extract_phase(dc, P, 'range', R, 'channel', ch)
%
%   输入:
%     dc - 数据立方体 [Nsamples, Nchirp, Nframe, nVirtual]
%     P  - radar_params 参数
%     可选名值对:
%       'range'   - 指定目标距离;不指定则自动用能量峰值 bin
%       'channel' - 通道选择:'auto'(默认,选最强通道)
%                           'combine'(相干合并)
%                           整数 1~4 指定通道
%       'clutter' - 静态杂波去除方法:'mean'(默认),'mti','none'
%
%   输出:
%     phase - 解包裹后的慢时间相位,已去直流 [Nframe,1] (rad)
%     disp  - 等效位移 = lambda/(4*pi) * phase [Nframe,1]
%     info  - 处理信息结构体:
%              .rangeBin  使用的距离 bin
%              .range     对应距离
%              .channel   使用的通道(若 auto,为所选通道号)
%              .raw_phase 原始相位(未解包裹)
%              .z_slow    慢时间复信号 [Nframe,1]
%
%   原理:
%     1. Range-FFT 得到距离谱
%     2. 在目标 bin 上,跨 chirp 相干积累(降噪声),取复值
%     3. 该复值相位随帧变化 = 4*pi*delta_R/lambda
%     4. 解包裹 + 去直流 -> 呼吸/心率位移信号
%     5. mm 级位移经 4*pi/lambda 放大为 rad 级相位
%        (60GHz 下 5mm 呼吸 = 4*pi rad,易检测)
%
%   注意:若目标 bin 静态杂波远强于人体,相位将被杂波钳制,
%        需配合多 bin 选择或角度分离(见 anti_interference 模块)。

    % --- 参数解析 ---
    opts = struct('range', [], 'channel', 'auto', 'clutter', 'mean', ...
                  'rangeMin', 0.3, 'rangeMax', 3.0, ...
                  'respBand', P.algo.respBand);
    opts = parse_kv(opts, varargin{:});

    Ns = P.adc.Nsamples;
    Nf = size(dc, 3);
    Nv = size(dc, 4);
    fr = P.adc.frameRate;

    % --- Range-FFT (快时间) ---
    win = hanning(Ns);
    X = fft(dc .* win, [], 1);     % [Ns,Nc,Nf,Nv] dim1=range bin

    % --- 目标距离 bin ---
    if isempty(opts.range)
        % 自动:基于生命能量(呼吸带)选 bin,避免选中静态杂波。
        % 纯能量峰值会选中强静态反射(墙/床),其呼吸带能量却很低;
        % 人体 bin 虽幅度可能弱,但呼吸带能量显著,故用生命能量选 bin。
        rangeBin = select_vital_bin(X, P, opts);
    else
        rangeBin = round(opts.range / P.rangeRes) + 1;
        rangeBin = max(1, min(Ns, rangeBin));
    end

    % --- 取目标 bin 的慢时间复信号,跨 chirp 相干积累 ---
    % X(rangeBin, :, :, :) -> [1, Nc, Nf, Nv]
    % 对 chirp 维(dim2)平均 -> [1, 1, Nf, Nv] -> squeeze -> [Nf, Nv]
    z_slow = squeeze(mean(X(rangeBin, :, :, :), 2));   % [Nf, Nv]

    % --- 通道选择 ---
    if isnumeric(opts.channel)
        % 直接指定通道编号
        ch = opts.channel;
        z = z_slow(:, ch);
    else
        switch lower(opts.channel)
            case "auto"
                ch_energy = sum(abs(z_slow).^2, 1);
                [~, ch] = max(ch_energy);
                z = z_slow(:, ch);
            case "combine"
                % 相干合并:对齐各通道相位后求和
                z = coherent_combine(z_slow);
                ch = 0;
            otherwise
                ch = 1;
                z = z_slow(:, ch);
        end
    end
    z = z(:);

    % --- 相位提取(生命体征核心)---
    % 正确顺序:先取复信号相位 -> 解包裹 -> 再去静态(直流)。
    % 不能先在复数域减均值!那样会破坏"小扰动叠加在强静态杂波上"
    % 的线性化关系(减均值后残余≈j*A*phi,相位退化为常量±π/2)。
    raw_phase = angle(z);
    phase = unwrap(raw_phase);

    % 静态杂波去除(作用于解包裹后的相位)
    phase = remove_clutter_phase(phase, opts.clutter);

    % 等效位移
    disp = P.rf.lambda / (4*pi) * phase;

    % --- 输出信息 ---
    info = struct();
    info.rangeBin = rangeBin;
    info.range    = (rangeBin-1) * P.rangeRes;
    info.channel  = ch;
    info.raw_phase = raw_phase;
    info.z_slow  = z;
    info.Nframe  = Nf;
end


% ============================================================
function s = parse_kv(s, varargin)
%PARSE_KV  解析 'name',value 名值对
    k = 1;
    while k <= numel(varargin)
        f = varargin{k};
        if isfield(s, f)
            s.(f) = varargin{k+1};
            k = k + 2;
        else
            error('未知参数: %s', f);
        end
    end
end


function z = coherent_combine(z_slow)
%COHERENT_COMBINE  相干合并多通道(相位对齐后求和)
%   补偿各通道相对第一通道的固定相位差,再求和
    Nv = size(z_slow, 2);
    z_ref = z_slow(:, 1);
    z = z_ref;
    for v = 2:Nv
        zv = z_slow(:, v);
        % 估计固定相位差
        R = sum(zv .* conj(z_ref));
        if abs(R) > 0
            ph = angle(R);
            z = z + zv .* exp(-1j*ph);
        end
    end
end


function phase = remove_clutter_phase(phase, method)
%REMOVE_CLUTTER_PHASE  静态杂波去除(作用于解包裹后的相位)
%   'mean' : 减均值(去除零频静态相位,即静态杂波/固定距离偏移)
%   'mti'  : 一阶差分高通(抑制缓慢漂移)
%   'none' : 不处理
    switch lower(method)
        case "mean"
            phase = phase - mean(phase);
        case "mti"
            phase = filter([1 -1], 1, phase);
            phase = phase - mean(phase);
        case "none"
            % 保留原始相位
        otherwise
            error('未知 clutter 方法: %s', method);
    end
end


function rangeBin = select_vital_bin(X, P, opts)
%SELECT_VITAL_BIN  基于生命能量(呼吸带)选择目标距离 bin
%   逐 bin 提取慢时间复信号,去直流后在呼吸频段带通滤波计算能量。
%   静态杂波(墙/床/家具)能量低,呼吸人体能量高,避免误选杂波 bin。
    Ns = P.adc.Nsamples;
    fr = P.adc.frameRate;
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
            y = z;
        end
        vitalEnergy(b) = sum(abs(y).^2);
    end
    [~, rangeBin] = max(vitalEnergy);
end

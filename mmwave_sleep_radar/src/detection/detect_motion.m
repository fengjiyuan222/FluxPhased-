function [motionFrames, info] = detect_motion(dc, P, rangeBin, varargin)
%DETECT_MOTION  体动事件检测(翻身/肢体运动)
%
%   [motionFrames, info] = detect_motion(dc, P, rangeBin)
%   [motionFrames, info] = detect_motion(dc, P, rangeBin, 'thresh', 0.5, ...
%                                        'window', 5, 'useDoppler', true)
%
%   输入:
%     dc       - 数据立方体 [Ns,Nc,Nf,Nv]
%     P        - 参数
%     rangeBin - 目标距离 bin
%     可选:
%       'thresh'     - 体动能量阈值,默认 P.algo.motionThresh
%       'window'     - 滑窗长度(帧),默认 P.algo.windowLen
%       'useDoppler' - 是否融合帧内多普勒能量,默认 true
%
%   输出:
%     motionFrames - 布尔序列 [Nf,1],true=该帧发生体动
%     info - 结构体:
%       .energy    体动能量曲线 [Nf,1]
%       .thresh    阈值
%       .dopplerEnergy 帧内多普勒能量 [Nf,1](若启用)
%       .dispEnergy    位移方差能量 [Nf,1]
%
%   算法:
%     1. 位移法:滑窗内位移方差,体动期方差骤增
%     2. 多普勒法:目标 bin 在帧内非零多普勒能量,
%        体动产生宽带多普勒,正常呼吸几乎无多普勒
%     3. 融合:两路能量归一化加权 -> 单一能量曲线
%     4. 阈值 + 形态学(去毛刺、合并短间隔) -> 体动帧
%
%   应用:睡眠分期(深睡体动少,浅睡/REM 多)、翻身检测。

    opts = struct('thresh', P.algo.motionThresh, ...
                  'window', P.algo.windowLen, ...
                  'useDoppler', true);
    opts = parse_kv(opts, varargin{:});

    Ns = P.adc.Nsamples;
    Nc = P.adc.Nchirp;
    Nf = size(dc, 3);
    Nv = size(dc, 4);
    fr = P.adc.frameRate;

    % --- 位移方差能量 ---
    [~, disp] = extract_phase(dc, P, 'range', (rangeBin-1)*P.rangeRes, ...
                              'channel', 'auto', 'clutter', 'mean');
    dispEnergy = sliding_var(disp(:), opts.window);

    % --- 多普勒能量 ---
    if opts.useDoppler
        dopEnergy = compute_doppler_energy(dc, P, rangeBin);
    else
        dopEnergy = zeros(Nf,1);
    end

    % --- 基线自适应归一化 ---
    % 用中位数估计"静卧基线"(呼吸/噪声水平),而非 max。
    % max 归一化在无体动时会把整个信号拉到 1,导致全检为体动。
    % 基线归一化后:静卧能量 ~1,体动能量 >>1,阈值可设 2~5 倍。
    baseDisp = median(dispEnergy) + eps;
    baseDop  = median(dopEnergy) + eps;
    dispEnergy = dispEnergy / baseDisp;
    dopEnergy  = dopEnergy  / baseDop;
    energy = 0.5*dispEnergy + 0.5*dopEnergy;

    % --- 阈值 + 形态学 ---
    % opts.thresh 解释为"相对基线的倍数",默认从 P.algo.motionThresh 取,
    % 若 <1.5(旧语义)则自动按基线倍数语义放大为合理默认。
    thr = opts.thresh;
    if thr < 1.5; thr = 3.0; end   % 兼容旧配置:过小则用基线倍数默认值
    motionFrames = energy >= thr;
    motionFrames = morph_clean(motionFrames, max(2, round(fr*0.2)));  % 合并<0.2s间隔
    motionFrames = remove_short(motionFrames, max(2, round(fr*0.15))); % 去<0.15s毛刺

    info = struct();
    info.energy = energy;
    info.thresh = thr;
    info.dopplerEnergy = dopEnergy;
    info.dispEnergy = dispEnergy;
    info.baselineDisp = baseDisp;
    info.baselineDop = baseDop;
end


% ============================================================
function e = sliding_var(x, w)
%SLIDING_VAR  滑窗方差
    N = numel(x);
    e = zeros(N,1);
    hw = floor(w/2);
    for i = 1:N
        i1 = max(1, i-hw); i2 = min(N, i+hw);
        e(i) = var(x(i1:i2));
    end
end


function de = compute_doppler_energy(dc, P, rangeBin)
%COMPUTE_DOPPLER能量  目标 bin 帧内非零多普勒能量
%   体动 -> 宽带多普勒;静卧呼吸 -> 仅零多普勒
    Ns = P.adc.Nsamples;
    Nc = P.adc.Nchirp;
    Nf = size(dc, 3);

    % Range-FFT
    X = fft(dc .* hanning(Ns), [], 1);
    % 目标 bin:跨 chirp FFT,取非零多普勒能量
    z = squeeze(mean(X(rangeBin, :, :, :), 4));   % [Nc, Nf]
    Z = fft(z .* hanning(Nc), [], 1);             % [Nc, Nf]
    Z = fftshift(Z, 1);
    % 排除零多普勒 bin(直流,含静态杂波)
    zeroBin = floor(Nc/2) + 1;
    Z(zeroBin, :) = 0;
    de = sum(abs(Z).^2, 1).';   % [Nf,1]
end


function out = morph_clean(b, gap)
%MORPH_CLEAN  合并间隔小于 gap 的相邻体动段
    idx = find(b);
    if isempty(idx); out = b; return; end
    out = b;
    % 找断点
    gaps = diff(idx);
    brk = find(gaps <= gap);
    for k = brk(:)'
        s = idx(k); e = idx(k+1);
        out(s:e) = true;
    end
end


function out = remove_short(b, minLen)
%REMOVE_SHORT  删除短于 minLen 的体动段
    out = b;
    [starts, ends] = find_runs(b);
    for k = 1:numel(starts)
        if ends(k) - starts(k) + 1 < minLen
            out(starts(k):ends(k)) = false;
        end
    end
end


function [s, e] = find_runs(b)
%FIND_RUNS  找连续 true 段起止
    b = [false; b(:); false];
    d = diff(double(b));
    s = find(d == 1);
    e = find(d == -1) - 1;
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

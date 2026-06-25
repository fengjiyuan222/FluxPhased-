function [dc, label] = generate_radar_data(P, scenario)
%GENERATE_RADAR_DATA  仿真 2T2R FMCW 雷达数据立方体(睡眠监测场景)
%
%   [dc, label] = generate_radar_data(P, scenario)
%
%   输入:
%     P        - radar_params() 参数结构体
%     scenario - scenarios() 场景结构体
%
%   输出:
%     dc    - 复数数据立方体 [Nsamples, Nchirp, Nframe, nVirtual]
%             维度说明:
%               dim1 快时间(ADC 采样)     -> Range-FFT
%               dim2 慢时间(帧内 chirp)   -> Doppler-FFT
%               dim3 帧索引               -> 生命体征相位
%               dim4 虚拟通道(2T2R=4)     -> Angle-FFT
%             注:已做 TDM 分离,4 个虚拟通道分别对应
%                TX0-RX0, TX0-RX1, TX1-RX0, TX1-RX1
%     label - 真值标签(供 evaluate_detection 评估)
%
%   物理模型:
%     FMCW 拍频信号 s_IF(n,k,f,v) = sum_m A_m * exp(j*phi)
%       phi = 2*pi*f_IF_m * n/Fs            (快时间,距离)
%           + 4*pi*R_m(t_fk)/lambda         (慢时间,生命体征)
%           + 2*pi*pos_v*sin(theta_m)/lambda (空间,角度)
%     其中 t_fk = f/frameRate + k*(Tchirp+Tidle)
%     R_m(t) = R0_m + 呼吸 + 心率 + 体动
%   关键:相位 4*pi*delta_R/lambda 对 mm 级位移极度敏感,
%   这是非接触生命体征检测的物理基础。

    Ns   = P.adc.Nsamples;          % 256
    Nc   = P.adc.Nchirp;            % 64
    Nf   = scenario.Nframe;
    Nv   = P.rf.nTX * P.rf.nRX;     % 4
    lam  = P.rf.lambda;
    slope= P.rf.slope;
    Fs   = P.adc.Fs;
    fr   = P.adc.frameRate;
    Tci  = P.adc.Tchirp + P.adc.Tidle;
    c0   = 3e8;

    % 虚拟天线位置 (2T2R 线性虚拟阵列)
    pos_v = [0 1 2 3] * P.rf.d_ant;

    % 时间网格
    n_idx = (0:Ns-1)';
    f_idx = (0:Nf-1)';
    k_idx = (0:Nc-1);
    t_frame = f_idx / fr;                       % [Nf,1] 帧慢时间
    t_fk    = t_frame + k_idx * Tci;            % [Nf,Nc] 细时间

    % 初始化
    dc = complex(zeros(Ns, Nc, Nf, Nv));

    % ================= 汇总所有散射体(目标+干扰) =================
    scat = collect_scatterers(scenario, t_fk, P);

    % ================= 逐散射体叠加回波 =================
    for m = 1:numel(scat)
        R0   = scat{m}.range;
        rcs  = scat{m}.rcs;
        th   = scat{m}.theta;
        disp_fk = scat{m}.disp_fk;     % [Nf,Nc] 位移
        is_human = scat{m}.is_human;

        A    = sqrt(rcs) / (R0^2) * 1e3;          % 简化雷达方程
        f_IF = 2 * slope * R0 / c0;                % 拍频(距离)

        % 快时间相位 [Ns,1,1,1]
        phi_fast = reshape(2*pi*f_IF * n_idx / Fs, Ns, 1, 1, 1);
        % 慢时间相位 [1,Nc,Nf,1]  (4*pi*R/lambda)
        % 注意:R_fk 是 [Nf,Nc],直接 reshape 到 [1,Nc,Nf,1] 会因
        % 列优先顺序导致 (f,k) 错位。必须先转置再 reshape。
        R_fk = R0 + disp_fk;
        phi_slow = reshape(4*pi * R_fk.' / lam, 1, Nc, Nf, 1);
        % 角度相位 [1,1,1,Nv]
        phi_ang = reshape(2*pi * pos_v * sin(deg2rad(th)) / lam, 1, 1, 1, Nv);

        dc = dc + A * exp(1j*(phi_fast + phi_slow + phi_ang));
    end

    % ================= 静态杂波(墙、床架、地板) =================
    % 在若干距离上叠加恒定相位的散射体,形成距离谱基线
    rng(2024);   % 固定随机种子(MATLAB/Octave 通用)
    n_clut = 8;
    for ic = 1:n_clut
        Rc  = 0.3 + 4.5*rand();          % 杂波距离
        Ac  = (0.05 + 0.2*rand()) / (Rc^2) * 1e3;
        fIc = 2*slope*Rc/c0;
        phi_c = 2*pi*rand();
        phi_fast = reshape(2*pi*fIc*n_idx/Fs, Ns, 1, 1, 1);
        phi_ang  = reshape(2*pi*pos_v.*(2*rand(1,4)-1)/lam, 1,1,1,Nv);
        dc = dc + Ac * exp(1j*(phi_fast + phi_c + phi_ang));
    end

    % ================= 热噪声 =================
    % 信噪比目标 ~ 25dB(人体目标),通过调节噪声方差实现
    sig_power = mean(abs(dc(:)).^2);
    snr_db = 25;
    noise_power = sig_power / (10^(snr_db/10));
    dc = dc + sqrt(noise_power/2) * (randn(Ns,Nc,Nf,Nv) + 1j*randn(Ns,Nc,Nf,Nv));

    % ================= 构造真值标签 =================
    label = struct();
    label.desc = scenario.desc;
    label.Nframe = Nf;
    label.frameRate = fr;
    label.t_frame = t_frame;                  % 帧时间轴
    label.rangeRes = P.rangeRes;
    label.rangeAxis = (0:Ns-1) * P.rangeRes;  % 距离轴
    label.human = [];                          % 人体真值
    h_idx = 0;
    for m = 1:numel(scat)
        if scat{m}.is_human
            h_idx = h_idx + 1;
            tgt = scat{m}.orig;
            label.human(h_idx).range = tgt.range;
            label.human(h_idx).theta = tgt.theta;
            label.human(h_idx).respRate = tgt.respRate;
            label.human(h_idx).hrRate = tgt.hrRate;
            label.human(h_idx).disp_fk = scat{m}.disp_fk;  % [Nf,Nc] 真实位移
            label.human(h_idx).range_bin = round(tgt.range / P.rangeRes) + 1;
            % 体动真值(布尔帧序列)
            motion_frames = false(Nf,1);
            for ev = 1:numel(tgt.motion)
                evr = tgt.motion{ev};
                motion_frames(evr(1):min(evr(2),Nf)) = true;
            end
            label.human(h_idx).motion_frames = motion_frames;
        end
    end
    label.has_curtain = isfield(scenario.interf,'curtain');
    label.has_blanket = isfield(scenario.interf,'blanket');
    label.has_apnea   = isfield(scenario.interf,'apnea_window');
end


% ============================================================
function scat = collect_scatterers(scenario, t_fk, P)
%COLLECT_SCATTERERS  将人体目标与干扰源统一为散射体列表
%   每个 scatterer 包含字段:
%     range, rcs, theta, disp_fk [Nf,Nc], is_human, orig
    scat = {};
    lam = P.rf.lambda;

    % --- 人体目标 ---
    for m = 1:numel(scenario.targets)
        tgt = scenario.targets{m};
        disp_fk = compute_human_disp(tgt, t_fk, scenario.interf, P);
        s = struct('range',tgt.range,'rcs',tgt.rcs,'theta',tgt.theta, ...
                   'disp_fk',disp_fk,'is_human',true,'orig',tgt);
        scat{end+1} = s;
    end

    % --- 窗帘干扰 ---
    if isfield(scenario.interf,'curtain')
        cu = scenario.interf.curtain;
        % 窗帘摆动:正弦 + 缓慢包络
        env = 0.7 + 0.3*sin(2*pi*0.05*t_fk);
        disp_fk = cu.amp * env .* sin(2*pi*cu.freq*t_fk + 1.0);
        s = struct('range',cu.range,'rcs',cu.rcs,'theta',cu.theta, ...
                   'disp_fk',disp_fk,'is_human',false,'orig',cu);
        scat{end+1} = s;
    end

    % --- 被子扰动 ---
    if isfield(scenario.interf,'blanket')
        bl = scenario.interf.blanket;
        % 被子扰动:准周期,带随机扰动
        rng(2024);
        noise = bl.amp*0.4*filter(1,[1 -0.95],randn(size(t_fk)));
        disp_fk = bl.amp*sin(2*pi*bl.freq*t_fk) + noise;
        s = struct('range',bl.range,'rcs',bl.rcs,'theta',0, ...
                   'disp_fk',disp_fk,'is_human',false,'orig',bl);
        scat{end+1} = s;
    end
end


function disp_fk = compute_human_disp(tgt, t_fk, interf, ~)
%COMPUTE_HUMAN_DISP  计算人体目标的位移序列 [Nf,Nc]
%   包含:呼吸 + 心率 + 体动事件
    [Nf, Nc] = size(t_fk);
    disp_fk = zeros(Nf, Nc);

    % 呼吸(可能受呼吸暂停影响)
    if tgt.respRate > 0
        resp_env = ones(Nf, Nc);
        if isfield(interf,'apnea_window')
            w = interf.apnea_window;
            resp_env(w(1):min(w(2),Nf), :) = 0.05;
        end
        disp_fk = disp_fk + tgt.respAmp .* resp_env .* ...
                  sin(2*pi*tgt.respRate*t_fk + 0.7);
    end

    % 心率
    if tgt.hrRate > 0
        disp_fk = disp_fk + tgt.hrAmp * sin(2*pi*tgt.hrRate*t_fk + 1.3);
    end

    % 体动事件
    for e = 1:numel(tgt.motion)
        ev = tgt.motion{e};            % [start,end,amp,freq]
        f0 = ev(1); f1 = min(ev(2), Nf);
        % 体动包络(钟形窗,前后渐入渐出)
        len = f1 - f0 + 1;
        win = 0.5*(1 - cos(2*pi*(0:len-1)'/(len-1)));   % 钟形窗
        win = win * ones(1, Nc);
        % 体动位移:高频正弦 + 随机
        rng(e);
        burst = ev(3) * (sin(2*pi*ev(4)*t_fk(f0:f1,:)) + 0.3*randn(len, Nc));
        disp_fk(f0:f1, :) = disp_fk(f0:f1, :) + burst .* win;
    end
end

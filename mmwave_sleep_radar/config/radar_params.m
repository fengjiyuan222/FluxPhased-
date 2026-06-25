function P = radar_params()
%RADAR_PARAMS  2T2R 毫米波雷达(睡眠监测)参数配置
%   返回结构体 P,集中管理所有雷达与算法参数。
%   修改本文件即可全局生效,无需改动各算法模块。
%
%   说明:本配置面向 60GHz/77GHz FMCW 雷达,2 发 2 收(2T2R)。
%   睡眠监测场景典型帧率 10~20Hz,关注 0.1~2.0Hz 的生命体征频段。

    % ====================== 射频参数 ======================
    P.rf.fc       = 60e9;            % 中心频率
    P.rf.lambda   = 3e8 / P.rf.fc;   % 波长
    P.rf.fstart   = 60e9;            % 扫频起始频率
    P.rf.fstop    = 64e9;            % 扫频终止频率
    P.rf.BW       = P.rf.fstop - P.rf.fstart;   % 扫频带宽 4GHz
    P.rf.Ptx      = 1e-3;            % 发射功率 1mW
    P.rf.nTX      = 2;               % 发射天线数
    P.rf.nRX      = 2;               % 接收天线数
    P.rf.d_ant    = 0.5 * P.rf.lambda;  % 天线间距

    % ====================== ADC / Chirp 参数 ======================
    P.adc.Fs        = 4e6;           % ADC 采样率 4MHz
    P.adc.Nsamples  = 256;           % 每个 chirp 的 ADC 采样点数
    P.adc.Tchirp    = 64e-6;          % 单 chirp 时长 64us
    P.adc.Tidle     = 16e-6;          % chirp 间隔
    P.adc.Nchirp    = 64;            % 每帧 chirp 数 (Doppler 维)
    P.adc.Nframe    = 600;           % 仿真总帧数(30s @ 20Hz)
    P.adc.frameRate = 20;            % 帧率 Hz (慢时间采样率)

    % 派生量(注意依赖顺序)
    P.rf.slope    = P.rf.BW / P.adc.Tchirp;     % 扫频斜率
    P.rangeRes   = 3e8 / (2 * P.rf.BW);               % 距离分辨率 = 3.75cm
    P.rangeMax   = P.adc.Nsamples * P.rangeRes;       % 最大不模糊距离 9.6m
    P.velRes     = P.rf.lambda / (2 * P.adc.Nchirp * (P.adc.Tchirp+P.adc.Tidle)); % 速度分辨率
    P.velMax     = P.rf.lambda / (4 * (P.adc.Tchirp+P.adc.Tidle));                % 最大不模糊速度

    % ====================== 算法参数 ======================
    % --- 呼吸频段:0.13~0.50 Hz (8~30 次/分) ---
    P.algo.respBand = [0.13 0.50];
    % --- 心率频段:0.80~2.00 Hz (48~120 次/分) ---
    P.algo.hrBand    = [0.80 2.00];
    % --- 体动检测:慢时间相位方差阈值 ---
    P.algo.motionThresh = 0.5;       % rad^2,体动能量阈值
    % --- 静态人体存在:目标 bin 相位标准差阈值 ---
    P.algo.presenceThresh = 0.02;    % rad
    % --- 多帧滑窗 ---
    P.algo.windowLen = 5;            % 状态平滑窗(帧)

    % ====================== 仿真场景默认目标 ======================
    % 人体目标:距离、呼吸频率、呼吸幅度(m)、心率、心率幅度(m)
    P.scene.human.range   = 1.5;
    P.scene.human.respRate= 18/60;   % 18 次/分 -> 0.30 Hz
    P.scene.human.respAmp = 5e-3;    % 5mm 胸壁起伏
    P.scene.human.hrRate  = 72/60;   % 72 次/分 -> 1.20 Hz
    P.scene.human.hrAmp   = 0.4e-3;  % 0.4mm 心搏位移
    P.scene.human.rcs     = 1.0;     % 人体等效 RCS

    % --- 干扰源 ---
    P.scene.curtain.range    = 2.2;  % 窗帘距离
    P.scene.curtain.freq     = 0.35; % 摆动频率 Hz
    P.scene.curtain.amp      = 0.08; % 摆动幅度 8cm
    P.scene.curtain.rcs      = 0.3;

    P.scene.blanket.freq     = 0.6;  % 被子扰动频率
    P.scene.blanket.amp      = 0.02; % 幅度 2cm

    % ====================== 输出/路径 ======================
    P.path.data  = fullfile(pwd,'data','raw');
    P.path.label = fullfile(pwd,'data','labels');
    P.path.fig   = fullfile(pwd,'output','figures');

    % 自动建目录
    for k = fieldnames(P.path)'
        d = P.path.(k{1});
        if ~exist(d,'dir'); mkdir(d); end
    end
end

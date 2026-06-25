%EXP2_BREATHING_RATE  实验2:呼吸频率估计与呼吸暂停检测
% =====================================================================
% 目标:掌握呼吸频率估计(FFT + 自相关),理解置信度与呼吸暂停判定。
%
% 步骤:
%   1. basic_sleep:估计呼吸频率,对比 FFT/自相关/auto 三种方法
%   2. apnea 场景:检测呼吸暂停事件
%   3. 心率估计(进阶,带谐波消除)
%   4. 可视化频谱、自相关、时频谱图
%
% 练习建议:
%   - 调整呼吸频段 P.algo.respBand,看对估计精度影响
%   - 在 apnea 场景用滑窗估计呼吸频率随时间变化(局部检测)
%   - 尝试不同的呼吸频率(12、20、25 次/分)
% =====================================================================

clear; clc;
setup_path();
P = radar_params();

%% 1. 正常呼吸估计
scen = scenarios('basic_sleep');
[dc, label] = generate_radar_data(P, scen);
[~, disp] = extract_phase(dc, P, 'channel','auto');

methods = {'fft','autocorr','auto'};
fprintf('\n--- basic_sleep 呼吸频率估计 ---\n');
fprintf('真值: %.1f 次/分\n', label.human(1).respRate*60);
for mi = 1:numel(methods)
    [rate, binfo] = detect_breathing(disp, P.adc.frameRate, ...
        'method', methods{mi}, 'minConf', 0);
    fprintf('  %-9s: %.1f 次/分  置信度 %.2f  %s\n', ...
        methods{mi}, binfo.rateBPM, binfo.confidence, ...
        ternary(binfo.isApnea,'(暂停)',''));
end

% 可视化
[rate, binfo] = detect_breathing(disp, P.adc.frameRate, 'method','auto');
figure('Name','呼吸估计','Position',[80 80 900 600]);
subplot(2,2,1);
plot(label.t_frame, binfo.filtered*1e3, 'LineWidth',1);
title(sprintf('呼吸带通信号 (估:%.1f BPM)', binfo.rateBPM));
xlabel('时间; ylabel('位移; grid on;

subplot(2,2,2);
plot(binfo.freqAxis, binfo.spectrum); xlim([0 1.5]);
title('频谱'); xlabel('频率; grid on;

subplot(2,2,3);
plot(binfo.lagAxis, binfo.autocorr);
title('自相关'); xlabel('滞后; xlim([0 10]); grid on;

subplot(2,2,4);
[S,F,T] = spectrogram_vital(disp, P.adc.frameRate, P.algo.respBand);
imagesc(T, F, 20*log10(S+eps));
title('呼吸时频谱图'); xlabel('时间; ylabel('频率;
set(gca,'YDir','normal'); colorbar;

%% 2. 呼吸暂停场景
scen2 = scenarios('apnea');
[dc2, label2] = generate_radar_data(P, scen2);
[~, disp2] = extract_phase(dc2, P, 'channel','auto');

% 滑窗局部呼吸估计
winLen = round(8*P.adc.frameRate);   % 8s 窗
step = round(2*P.adc.frameRate);     % 2s 步进
Nf = numel(disp2);
rates = nan(floor((Nf-winLen)/step)+1, 1);
t_mid = zeros(size(rates));
for w = 1:numel(rates)
    f0 = (w-1)*step + 1; f1 = min(f0+winLen-1, Nf);
    seg = disp2(f0:f1);
    [r, ~] = detect_breathing(seg, P.adc.frameRate, 'minConf', 0.3);
    rates(w) = r*60;
    t_mid(w) = label2.t_frame(round((f0+f1)/2));
end

figure('Name','呼吸暂停检测','Position',[80 80 900 500]);
subplot(2,1,1);
plot(label2.t_frame, disp2*1e3, 'LineWidth',1);
hold on;
w = label2.has_apnea * 1;   % 占位
yl = ylim;
if label2.has_apnea
    aw = scen2.interf.apnea_window;
    plot([aw(1) aw(1)]/P.adc.frameRate, yl, 'r--');
    plot([aw(2) aw(2)]/P.adc.frameRate, yl, 'r--');
end
title('位移波形(红虚线=呼吸暂停起止)');
xlabel('时间; ylabel('位移; grid on;

subplot(2,1,2);
plot(t_mid, rates, '-o', 'LineWidth',1.5); hold on;
plot([0 t_mid(end)], [0 0], 'k:');
title('滑窗呼吸频率(8s 窗,2s 步)');
xlabel('时间; ylabel('呼吸频率;
ylim([-5 35]); grid on;
fprintf('\n--- apnea 场景 ---\n');
fprintf('暂停窗: 第 %d~%d 帧, 期间呼吸频率估计应跌至 NaN/0\n', ...
    scen2.interf.apnea_window);

%% 3. 心率(进阶)
[~, disp3] = extract_phase(dc, P, 'channel','auto');
[respRate, ~] = detect_breathing(disp3, P.adc.frameRate);
[hr, hrinfo] = detect_heart_rate(disp3, P.adc.frameRate, 'respRate', respRate);
fprintf('\n--- 心率估计 ---\n');
fprintf('真值心率: %.1f 次/分\n', label.human(1).hrRate*60);
fprintf('估计心率: %.1f 次/分 (置信度 %.2f)\n', hrinfo.rateBPM, hrinfo.confidence);

fprintf('\n[实验2完成] 进入实验3练习体动检测。\n');

function s = ternary(c,a,b); if c; s=a; else; s=b; end; end

%EXP1_BASIC_DETECTION  实验1:基础检测(距离谱、人体存在、相位提取)
% =====================================================================
% 目标:熟悉 2T2R 数据立方体结构,理解 Range-FFT 与相位提取,
%       完成人体存在检测与呼吸信号可视化。
%
% 步骤:
%   1. 生成 'basic_sleep' 场景数据
%   2. 绘制距离-幅度谱,理解目标定位
%   3. 绘制单帧 Range-Doppler 谱
%   4. 人体存在检测(detect_presence)
%   5. 相位提取 + 等效位移波形
%   6. 评估检测结果与真值偏差
%
% 练习建议(自行尝试):
%   - 修改 radar_params.m 中 P.adc.Nsamples,观察距离分辨率变化
%   - 把人体距离改为 2.5m,看检测是否仍准确
%   - 降低 SNR(修改 generate_radar_data 噪声),观察检测鲁棒性
% =====================================================================

clear; clc;
setup_path();
P = radar_params();

%% 1. 生成数据
scenario_name = 'basic_sleep';
scen = scenarios(scenario_name);
[dc, label] = generate_radar_data(P, scen);
fprintf('场景: %s\n数据立方体: %s (Ns, Nc, Nf, Nv)\n', ...
    scen.desc, mat2str(size(dc)));

%% 2. 距离-幅度谱
[RP, rangeAxis, peakBin] = range_profile(dc, P);

figure('Name','距离谱','Position',[100 100 800 400]);
subplot(1,2,1);
plot(rangeAxis, 10*log10(squeeze(mean(mean(mean(RP,4),3),2)) + eps));
hold on;
if ~isempty(label.human)
    yl = ylim;
    plot([label.human(1).range label.human(1).range], yl, 'r--', 'LineWidth',1.5);
end
xlabel('距离; ylabel('能量;
title('距离-幅度谱'); grid on;

subplot(1,2,2);
% 取人体存在检测的"生命能量"谱
[present, pinfo] = detect_presence(dc, P);
plot(pinfo.rangeAxis, pinfo.vitalEnergy, 'LineWidth',1.2);
hold on;
if ~isempty(label.human)
    plot([label.human(1).range label.human(1).range], ylim, 'r--','LineWidth',1.5);
    plot(pinfo.range, pinfo.vitalEnergy(pinfo.rangeBin), 'k^','MarkerSize',10,'MarkerFaceColor','k');
end
xlabel('距离; ylabel('生命能量(归一化)');
title(sprintf('人体存在: %s (bin%d, %.2fm)', ...
    yes_no(present), pinfo.rangeBin, pinfo.range));
grid on;

%% 3. 单帧 Range-Doppler 谱
f_mid = round(size(dc,3)/2);
dc_frame = dc(:,:,f_mid,:);
[RD, rAx, dAx] = range_doppler_map(dc_frame, P);
figure('Name','Range-Doppler','Position',[100 100 700 500]);
imagesc(rAx, dAx, squeeze(mean(RD,3)));
set(gca,'YDir','normal'); colorbar;
xlabel('距离; ylabel('速度;
title(sprintf('第 %d 帧 Range-Doppler 图\n(静卧目标应在零多普勒)', f_mid));

%% 4. 相位提取
[phase, disp, exinfo] = extract_phase(dc, P, 'channel','auto');
figure('Name','相位与位移','Position',[100 100 900 400]);
subplot(1,2,1);
plot(label.t_frame, phase, 'LineWidth',1.2);
xlabel('时间; ylabel('相位;
title('解包裹相位(去直流)'); grid on;
subplot(1,2,2);
plot(label.t_frame, disp*1e3, 'LineWidth',1.2); hold on;
if ~isempty(label.human)
    plot(label.t_frame, label.human(1).disp_fk(:,1)*1e3, 'r--','LineWidth',1);
    legend('检测位移','真值位移');
end
xlabel('时间; ylabel('位移;
title('等效胸壁位移'); grid on;

%% 5. 评估
result = struct('presence',present, 'range',pinfo.range, 'rangeBin',pinfo.rangeBin);
m = evaluate_detection(result, label);
fprintf('\n=== 评估 ===\n');
fprintf('人体存在: %d (真值 %d)\n', present, ~isempty(label.human));
if isfield(m,'range_err_m')
    fprintf('距离误差: %.3f m\n', m.range_err_m);
end

fprintf('\n[实验1完成] 进入实验2练习呼吸频率估计。\n');

function s = yes_no(b)
    if b; s = '是'; else; s = '否'; end
end

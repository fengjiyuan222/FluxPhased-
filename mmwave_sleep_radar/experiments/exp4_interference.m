%EXP4_INTERFERENCE  实验4:抗干扰(窗帘 + 被子扰动)
% =====================================================================
% 目标:对比干扰抑制前后检测效果,理解抗干扰策略。
%
% 步骤:
%   A. 窗帘摆动干扰
%      1. 用 naive 能量峰值 bin 选目标 -> 可能误选窗帘 bin
%      2. suppress_curtain 基于生命体征一致性重选 -> 正确人体 bin
%      3. 呼吸频率估计对比
%
%   B. 被子扰动干扰
%      1. 直接相位 -> 频谱含被子宽带成分
%      2. filter_blanket 梳状/维纳滤波 -> 干净呼吸
%      3. 被子指数评估
%
% 练习建议:
%   - 调整窗帘距离/幅度,测试 suppress_curtain 边界
%   - 对比 comb vs wiener 滤波效果
%   - 在 curtain + blanket 同时场景(full_challenge)测试联合抗干扰
% =====================================================================

clear; clc;
setup_path();
P = radar_params();

%% ===== A. 窗帘干扰 =====
fprintf('============ A. 窗帘摆动干扰 ============\n');
scen = scenarios('curtain_interf');
[dc, label] = generate_radar_data(P, scen);
fprintf('场景: %s\n', scen.desc);
fprintf('真值: 人体 @ %.2fm, 窗帘 @ %.2fm\n', ...
    label.human(1).range, scen.interf.curtain.range);

% A1. naive 峰值 bin
[~, rinfo] = range_profile(dc, P);
naive_bin = rinfo;
fprintf('Naive 峰值 bin: %d (%.2fm) %s\n', naive_bin, (naive_bin-1)*P.rangeRes, ...
    if_then(naive_bin==label.human(1).range_bin, '-> 正确(人体)', '-> 错误(可能是窗帘)'));

% A2. suppress_curtain
[humanBin, scinfo] = suppress_curtain(dc, P);
fprintf('suppress_curtain 选定 bin: %d (%.2fm)\n', humanBin, (humanBin-1)*P.rangeRes);
fprintf('  理由: %s\n', scinfo.reason);

% A3. 呼吸估计对比
[~, disp_naive] = extract_phase(dc, P, 'range', (naive_bin-1)*P.rangeRes);
[~, disp_clean] = extract_phase(dc, P, 'range', (humanBin-1)*P.rangeRes);
[r_naive, bi_naive] = detect_breathing(disp_naive, P.adc.frameRate);
[r_clean, bi_clean] = detect_breathing(disp_clean, P.adc.frameRate);
gt = label.human(1).respRate*60;
fprintf('呼吸频率估计:\n');
fprintf('  真值:       %.1f BPM\n', gt);
fprintf('  naive bin:  %.1f BPM (置信度 %.2f)\n', bi_naive.rateBPM, bi_naive.confidence);
fprintf('  抑制后:     %.1f BPM (置信度 %.2f)\n', bi_clean.rateBPM, bi_clean.confidence);

% 可视化
figure('Name','窗帘抑制','Position',[60 60 900 600]);
subplot(2,1,1);
plot(scinfo.rangeAxis, scinfo.score, 'LineWidth',1.5); hold on;
plot([label.human(1).range label.human(1).range], ylim, 'g-', 'LineWidth',2);
plot([scen.interf.curtain.range scen.interf.curtain.range], ylim, 'r--', 'LineWidth',1.5);
plot((humanBin-1)*P.rangeRes, scinfo.score(humanBin), 'k^','MarkerSize',12,'MarkerFaceColor','k');
legend('评分','真值人体','真值窗帘','选定 bin','Location','best');
title('窗帘抑制: 生命体征一致性评分'); xlabel('距离; ylabel('评分'); grid on;

subplot(2,1,2);
plot(bi_clean.freqAxis, bi_clean.spectrum, 'b'); hold on;
plot(bi_naive.freqAxis, bi_naive.spectrum, 'r--');
xlim([0 1.2]);
legend('抑制后频谱','naive 频谱');
title('呼吸频谱对比'); xlabel('频率; grid on;

%% ===== B. 被子扰动 =====
fprintf('\n============ B. 被子扰动干扰 ============\n');
scen2 = scenarios('blanket_interf');
[dc2, label2] = generate_radar_data(P, scen2);
fprintf('场景: %s\n', scen2.desc);
[~, disp_raw] = extract_phase(dc2, P, 'channel','auto');

% B1. 原始
[r_raw, br_raw] = detect_breathing(disp_raw, P.adc.frameRate);
fprintf('原始: 呼吸 %.1f BPM (置信度 %.2f), 真值 %.1f BPM\n', ...
    br_raw.rateBPM, br_raw.confidence, label2.human(1).respRate*60);

% B2. comb 滤波
[clean_comb, fc_comb] = filter_blanket(disp_raw, P.adc.frameRate, 'method','comb');
[r_comb, br_comb] = detect_breathing(clean_comb, P.adc.frameRate);
fprintf('comb 滤波: 呼吸 %.1f BPM (置信度 %.2f), 被子指数 %.2f\n', ...
    br_comb.rateBPM, br_comb.confidence, fc_comb.blanketIndex);

% B3. wiener 滤波
[clean_wiener, fc_w] = filter_blanket(disp_raw, P.adc.frameRate, 'method','wiener');
[r_wiener, br_wiener] = detect_breathing(clean_wiener, P.adc.frameRate);
fprintf('wiener 滤波: 呼吸 %.1f BPM (置信度 %.2f), 被子指数 %.2f\n', ...
    br_wiener.rateBPM, br_wiener.confidence, fc_w.blanketIndex);

figure('Name','被子抑制','Position',[60 60 900 600]);
subplot(2,1,1);
plot(label2.t_frame, disp_raw*1e3, 'Color',[0.6 0.6 0.6]); hold on;
plot(label2.t_frame, clean_comb*1e3, 'b', 'LineWidth',1);
plot(label2.t_frame, clean_wiener*1e3, 'r--', 'LineWidth',1);
legend('原始','comb','wiener');
title('被子扰动滤波后信号'); xlabel('时间; ylabel('位移; grid on;

subplot(2,1,2);
nfft=1024; faxis = P.adc.frameRate*(0:nfft/2)/nfft;
Spec_raw = abs(fft(disp_raw.*hanning(numel(disp_raw)), nfft)); Spec_raw = Spec_raw(1:nfft/2+1);
Spec_comb = abs(fft(clean_comb.*hanning(numel(clean_comb)), nfft)); Spec_comb = Spec_comb(1:nfft/2+1);
plot(faxis, Spec_raw, 'Color',[0.6 0.6 0.6]); hold on;
plot(faxis, Spec_comb, 'b', 'LineWidth',1.2);
xlim([0 1.5]);
legend('原始频谱','comb 后');
title(sprintf('频谱(被子指数 %.2f, %s)', fc_comb.blanketIndex, ...
    ternary(fc_comb.hasBlanket,'检测到被子','无明显被子')));
xlabel('频率; grid on;

fprintf('\n[实验4完成] 进入实验5运行完整流水线。\n');

function s = if_then(c,a,b); if c; s=a; else; s=b; end; end
function s = ternary(c,a,b); if c; s=a; else; s=b; end; end

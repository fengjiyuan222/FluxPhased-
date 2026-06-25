%EXP5_FULL_PIPELINE  实验5:完整流水线 + 多目标分离
% =====================================================================
% 目标:集成所有模块,在综合挑战场景与多目标场景上端到端运行,
%       输出睡眠状态报告;演示 2T2R 多目标角度分离能力。
%
% 场景:
%   A. full_challenge: 单人 + 窗帘 + 被子 + 中途体动
%   B. multi_target:  双人不同距离不同角度
%
% 练习建议:
%   - 在不同 SNR 下测试流水线稳定性
%   - 修改 run_pipeline.m 中睡眠分期阈值,对比效果
%   - 扩展为多帧滑窗实时输出(模拟产品运行)
% =====================================================================

clear; clc;
setup_path();
P = radar_params();

%% ===== A. 综合挑战场景 =====
fprintf('============ A. 综合挑战场景(full_challenge)============\n');
scen = scenarios('full_challenge');
[dc, label] = generate_radar_data(P, scen);
fprintf('场景: %s\n', scen.desc);
fprintf('真值: 人体 @ %.2fm, 呼吸 %.1f BPM, 心率 %.1f BPM\n', ...
    label.human(1).range, label.human(1).respRate*60, label.human(1).hrRate*60);

[state, result] = run_pipeline(dc, P, label);

fprintf('\n--- 睡眠状态报告 ---\n');
fprintf('  是否在床:   %s\n', yes_no(state.present));
fprintf('  人体距离:   %.2f m (真值 %.2f m)\n', state.range, label.human(1).range);
fprintf('  呼吸频率:   %.1f BPM (真值 %.1f, 置信度 %.2f)\n', ...
    state.respRate*60, label.human(1).respRate*60, state.respConf);
fprintf('  心率:       %.1f BPM (真值 %.1f)\n', ...
    state.heartRate*60, label.human(1).hrRate*60);
fprintf('  体动占比:   %.1f%%\n', state.motionRatio*100);
fprintf('  被子指数:   %.2f (%s)\n', state.blanketIndex, ...
    yes_no(result.blanketInfo.hasBlanket));
fprintf('  呼吸暂停:   %s\n', yes_no(state.isApnea));
fprintf('  >>> 睡眠分期: %s <<<\n', state.sleepStage);

% 评估
res_eval = struct('presence',state.present,'range',state.range, ...
    'respRate',state.respRate,'motionFrames',result.motionFrames);
m = evaluate_detection(res_eval, label);
fprintf('\n--- 评估指标 ---\n');
if isfield(m,'range_err_m'); fprintf('  距离误差: %.3f m\n', m.range_err_m); end
if isfield(m,'resp_err_bpm'); fprintf('  呼吸误差: %.1f BPM (%.1f%%)\n', ...
    m.resp_err_bpm, m.resp_err_pct); end
if isfield(m,'motion_iou'); fprintf('  体动 IoU: %.2f (P=%.2f R=%.2f)\n', ...
    m.motion_iou, m.motion_precision, m.motion_recall); end

% 综合可视化
figure('Name','完整流水线','Position',[40 40 1000 700]);
subplot(3,1,1);
plot(label.t_frame, result.disp*1e3, 'Color',[0.7 0.7 0.7]); hold on;
plot(label.t_frame, result.breathingInfo.filtered*1e3, 'b','LineWidth',1);
gt_mf = label.human(1).motion_frames;
gt_t = find(gt_mf); for k=1:numel(gt_t)
    plot([label.t_frame(gt_t(k)) label.t_frame(gt_t(k))], ylim, 'r:'); end
title('位移波形(灰=原始,蓝=呼吸带通,红区=真值体动)');
ylabel('位移; grid on;

subplot(3,1,2);
[S,F,T] = spectrogram_vital(result.disp, P.adc.frameRate, [0.1 2.5]);
imagesc(T, F, 20*log10(S+eps)); set(gca,'YDir','normal'); colorbar;
title('生命体征时频谱图(呼吸+心率)');
ylabel('频率;

subplot(3,1,3);
plot(label.t_frame, result.motionInfo.energy, 'g','LineWidth',1); hold on;
plot([0 label.t_frame(end)], [result.motionInfo.thresh result.motionInfo.thresh], 'k--');
plot(label.t_frame, double(result.motionFrames), 'b','LineWidth',1);
title(sprintf('体动检测 (IoU=%.2f, 占比 %.1f%%)', ...
    safe_get(m,'motion_iou'), state.motionRatio*100));
xlabel('时间; grid on;

%% ===== B. 多目标分离 =====
fprintf('\n\n============ B. 多目标分离(multi_target)============\n');
scen2 = scenarios('multi_target');
[dc2, label2] = generate_radar_data(P, scen2);
fprintf('场景: %s\n', scen2.desc);
for i = 1:numel(label2.human)
    fprintf('  目标%d: %.2fm @ %g°, 呼吸 %.1f BPM\n', ...
        i, label2.human(i).range, label2.human(i).theta, label2.human(i).respRate*60);
end

[targets, mtinfo] = separate_multi_target(dc2, P, 'method','mvdr');
fprintf('\n分离到 %d 个目标:\n', numel(targets));
for i = 1:numel(targets)
    fprintf('  目标%d: %.2fm @ %.1f°, 呼吸 %.1f BPM (置信度 %.2f)\n', ...
        i, targets(i).range, targets(i).angle, ...
        safe_rate(targets(i).respRate), targets(i).respConf);
end

figure('Name','多目标角度谱','Position',[40 40 900 400]);
selBins = mtinfo.rangeBins;
for i = 1:numel(selBins)
    b = selBins(i);
    subplot(1,numel(selBins),i);
    plot(mtinfo.angleAxis, 10*log10(mtinfo.angleSpec{b}+eps), 'LineWidth',1);
    hold on;
    for j = 1:numel(label2.human)
        if abs((b-1)*P.rangeRes - label2.human(j).range) < P.rangeRes
            plot([label2.human(j).theta label2.human(j).theta], ylim, 'r--','LineWidth',1.5);
        end
    end
    title(sprintf('bin%d (%.2fm)', b, (b-1)*P.rangeRes));
    xlabel('角度; ylabel('dB'); grid on;
end
sgtitle('MVDR 角度谱(红虚线=真值角度)');

fprintf('\n[全部5个实验完成] 可参考 README.md 了解更多扩展方向。\n');

function s = yes_no(b); if b; s='是'; else; s='否'; end; end
function v = safe_get(s,f); if isfield(s,f); v=s.(f); else; v=NaN; end; end
function r = safe_rate(x); if isnan(x); r=NaN; else; r=x*60; end; end

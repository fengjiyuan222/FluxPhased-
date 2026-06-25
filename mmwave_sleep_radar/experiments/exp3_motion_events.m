%EXP3_MOTION_EVENTS  实验3:体动事件检测
% =====================================================================
% 目标:掌握体动检测(位移方差 + 多普勒能量融合),评估时序 IoU。
%
% 步骤:
%   1. body_motion 场景:第 140~165 帧翻身
%   2. 位移方差能量 + 多普勒能量双通道对比
%   3. 阈值检测 + 形态学清理
%   4. IoU / 精确率 / 召回率评估
%   5. 仅用位移 vs 融合多普勒 的对比
%
% 练习建议:
%   - 调阈值 P.algo.motionThresh,观察 P-R 权衡
%   - 修改体动幅度/频率,测试检测下限
%   - 在 full_challenge 场景(含干扰)运行,看误检率
% =====================================================================

clear; clc;
setup_path();
P = radar_params();

%% 1. 数据
scen = scenarios('body_motion');
[dc, label] = generate_radar_data(P, scen);
% 用真值距离 bin(产品中由 detect_presence 给出)
rb = label.human(1).range_bin;

%% 2. 体动检测(融合)
[motionFrames, minfo] = detect_motion(dc, P, rb, 'useDoppler', true);

%% 3. 仅位移 vs 融合
[motionDisp, ~] = detect_motion(dc, P, rb, 'useDoppler', false);

gt = label.human(1).motion_frames;
Nf = numel(gt);

%% 4. 评估
res_fused = struct('motionFrames', motionFrames);
res_disp = struct('motionFrames', motionDisp);
m_fused = evaluate_detection(res_fused, label);
m_disp = evaluate_detection(res_disp, label);

fprintf('=== 体动检测评估 ===\n');
fprintf('                IoU    精确率  召回率\n');
fprintf('仅位移:        %.3f  %.3f   %.3f\n', ...
    m_disp.motion_iou, m_disp.motion_precision, m_disp.motion_recall);
fprintf('位移+多普勒:   %.3f  %.3f   %.3f\n', ...
    m_fused.motion_iou, m_fused.motion_precision, m_fused.motion_recall);

%% 5. 可视化
figure('Name','体动检测','Position',[80 80 900 600]);
subplot(3,1,1);
plot(label.t_frame, minfo.dispEnergy, 'LineWidth',1); hold on;
yl = ylim;
gt_t = find(gt); for k=1:numel(gt_t)
    plot([label.t_frame(gt_t(k)) label.t_frame(gt_t(k))], yl, 'r:'); end
title('位移方差能量(红区=真值体动)'); ylabel('归一化能量'); grid on;

subplot(3,1,2);
plot(label.t_frame, minfo.dopplerEnergy, 'LineWidth',1, 'Color',[0.85 0.33 0.1]);
hold on;
for k=1:numel(gt_t)
    plot([label.t_frame(gt_t(k)) label.t_frame(gt_t(k))], ylim, 'r:'); end
title('多普勒能量'); ylabel('归一化能量'); grid on;

subplot(3,1,3);
plot(label.t_frame, minfo.energy, 'LineWidth',1.5, 'Color',[0 0.5 0]); hold on;
plot([0 label.t_frame(end)], [minfo.thresh minfo.thresh], 'k--', 'LineWidth',1);
plot(label.t_frame, double(motionFrames)*max(minfo.energy), 'b', 'LineWidth',1);
for k=1:numel(gt_t)
    plot([label.t_frame(gt_t(k)) label.t_frame(gt_t(k))], ylim, 'r:'); end
title(sprintf('融合能量 + 检测结果 (IoU=%.2f)', m_fused.motion_iou));
xlabel('时间; ylabel('能量'); legend('融合能量','阈值','检测','真值','Location','best');
grid on;

fprintf('\n[实验3完成] 进入实验4练习抗干扰。\n');

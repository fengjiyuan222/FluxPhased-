function m = evaluate_detection(result, label)
%EVALUATE_DETECTION  评估检测结果与真值的偏差
%
%   m = evaluate_detection(result, label)
%
%   输入:
%     result - 检测结果结构体(可含字段):
%       .presence   布尔,是否检测到人体
%       .rangeBin   / .range
%       .respRate   呼吸频率
%       .motionFrames 体动帧布尔序列 [Nf,1]
%       .targets    (多目标) 结构体数组
%     label  - generate_radar_data 返回的 label
%
%   输出:
%     m - 指标结构体,按可用字段自动计算:
%       .presence_acc  人体存在准确率(布尔对比)
%       .range_err_m   距离误差
%       .resp_err_bpm   呼吸频率误差(次/分)
%       .resp_err_pct   呼吸频率相对误差
%       .motion_iou     体动帧 IoU
%       .motion_precision / .motion_recall
%
%   说明:仅对结果中存在的字段计算;真值取 label.human(1)。

    m = struct();
    h = label.human;
    has_human = ~isempty(h);

    % 人体存在
    if isfield(result,'presence')
        gt_present = has_human;
        if has_human
            m.presence_acc = (result.presence == gt_present);
        elseif result.presence
            m.presence_acc = 0;   % 误检
        else
            m.presence_acc = 1;   % 空床正确识别为无人
        end
    end

    if has_human
        h1 = h(1);
        % 距离
        if isfield(result,'range') && ~isempty(result.range)
            m.range_err_m = abs(result.range - h1.range);
        elseif isfield(result,'rangeBin') && ~isempty(result.rangeBin)
            m.range_err_m = abs((result.rangeBin-1)*label.rangeRes - h1.range);
        end
        % 呼吸频率
        if isfield(result,'respRate') && ~isempty(result.respRate) && isfinite(result.respRate)
            gt = h1.respRate;
            if gt > 0
                m.resp_err_bpm = abs(result.respRate*60 - gt*60);
                m.resp_err_pct = m.resp_err_bpm / (gt*60) * 100;
            end
        end
        % 体动
        if isfield(result,'motionFrames') && ~isempty(result.motionFrames)
            gt_motion = h1.motion_frames;
            N = min(numel(result.motionFrames), numel(gt_motion));
            pred = result.motionFrames(1:N) > 0;
            gt = gt_motion(1:N) > 0;
            tp = sum(pred & gt);
            fp = sum(pred & ~gt);
            fn = sum(~pred & gt);
            m.motion_iou = tp / (tp + fp + fn + eps);
            m.motion_precision = tp / (tp + fp + eps);
            m.motion_recall = tp / (tp + fn + eps);
        end
    end

    % 多目标
    if isfield(result,'targets') && isfield(label,'human')
        m.n_targets_pred = numel(result.targets);
        m.n_targets_gt = numel(label.human);
    end
end

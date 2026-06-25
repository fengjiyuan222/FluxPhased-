function [state, result] = run_pipeline(dc, P, label)
%RUN_PIPELINE  完整睡眠监测流水线(集成所有模块)
%
%   [state, result] = run_pipeline(dc, P, label)
%
%   流水线:
%     1. 人体存在检测(detect_presence)
%     2. 窗帘干扰抑制(suppress_curtain) -> 目标 bin
%     3. 相位提取(extract_phase)
%     4. 被子扰动滤波(filter_blanket)
%     5. 呼吸频率估计(detect_breathing)
%     6. 心率估计(detect_heart_rate,带呼吸谐波消除)
%     7. 体动检测(detect_motion)
%     8. 睡眠状态判定(综合:清醒/浅睡/深睡/呼吸暂停/离床)
%
%   输出:
%     state  - 睡眠状态结构体:
%       .present      是否在床
%       .range        人体距离
%       .respRate     呼吸频率
%       .respConf     呼吸置信度
%       .heartRate    心率
%       .isApnea      呼吸暂停
%       .motionRatio  体动占比(0~1)
%       .sleepStage   '离床'/'清醒'/'浅睡'/'深睡'/'呼吸暂停'
%     result - 详细结果(presence, phase, disp, breathing info, motion info)

    result = struct();

    % 1. 人体存在
    [present, pinfo] = detect_presence(dc, P);
    result.presence = present;
    result.presenceInfo = pinfo;

    if ~present
        state = struct('present',false,'range',NaN,'respRate',NaN, ...
            'respConf',0,'heartRate',NaN,'isApnea',false, ...
            'motionRatio',0,'sleepStage','离床');
        result.range = NaN;
        return;
    end

    % 2. 窗帘抑制 + bin 选择
    [humanBin, scinfo] = suppress_curtain(dc, P);
    result.suppressInfo = scinfo;
    result.rangeBin = humanBin;
    result.range = (humanBin-1)*P.rangeRes;

    % 3. 相位提取(用抗干扰后的 bin)
    [phase, disp, exinfo] = extract_phase(dc, P, 'range', result.range, 'channel','auto');
    result.phase = phase;
    result.disp = disp;
    result.extractInfo = exinfo;

    % 4. 被子滤波
    [dispClean, blinfo] = filter_blanket(disp, P.adc.frameRate, 'method','comb');
    result.blanketInfo = blinfo;

    % 5. 呼吸估计(用滤波后信号)
    [respRate, brinfo] = detect_breathing(dispClean, P.adc.frameRate);
    result.breathingInfo = brinfo;

    % 6. 心率(带呼吸谐波消除)
    [heartRate, hrinfo] = detect_heart_rate(dispClean, P.adc.frameRate, 'respRate', respRate);
    result.heartInfo = hrinfo;

    % 7. 体动检测
    [motionFrames, motinfo] = detect_motion(dc, P, humanBin, 'useDoppler', true);
    result.motionFrames = motionFrames;
    result.motionInfo = motinfo;
    motionRatio = sum(motionFrames) / numel(motionFrames);

    % 8. 睡眠状态判定
    isApnea = brinfo.isApnea;
    if isApnea
        sleepStage = '呼吸暂停';
    elseif motionRatio > 0.15
        sleepStage = '清醒';
    elseif ~isnan(respRate) && respRate <= 0.25   % <15 次/分 偏深睡
        sleepStage = '深睡';
    else
        sleepStage = '浅睡';
    end

    state = struct('present',true, 'range',result.range, ...
        'respRate', respRate, 'respConf', brinfo.confidence, ...
        'heartRate', heartRate, 'isApnea', isApnea, ...
        'motionRatio', motionRatio, 'sleepStage', sleepStage, ...
        'blanketIndex', blinfo.blanketIndex);
end

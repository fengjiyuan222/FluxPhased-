%VERIFY_PIPELINE  验证脚本:跑通核心流水线,检查无运行错误
%   octave --no-gui --eval "verify_pipeline"
graphics_toolkit('gnuplot');   % headless 兼容
warning('off','Octave:missing-grace');

try
    setup_path();
    P = radar_params();
    fprintf('OK radar_params: 距离分辨率=%.3fm, 帧率=%dHz\n', P.rangeRes, P.adc.frameRate);
catch e; fprintf('FAIL radar_params: %s\n', e.message); exit(1); end

try
    scen = scenarios('basic_sleep');
    [dc, label] = generate_radar_data(P, scen);
    fprintf('OK generate: dc=%s, label.human(1).range=%.2fm, resp=%.1fBPM\n', ...
        mat2str(size(dc)), label.human(1).range, label.human(1).respRate*60);
catch e; fprintf('FAIL generate: %s\n', e.message); exit(1); end

try
    [RP, rAx, pkBin] = range_profile(dc, P);
    fprintf('OK range_profile: peakBin=%d (%.2fm)\n', pkBin, (pkBin-1)*P.rangeRes);
catch e; fprintf('FAIL range_profile: %s\n', e.message); exit(1); end

try
    [present, pinfo] = detect_presence(dc, P);
    fprintf('OK detect_presence: present=%d, range=%.2fm\n', present, pinfo.range);
catch e; fprintf('FAIL detect_presence: %s\n', e.message); exit(1); end

try
    [phase, disp, ex] = extract_phase(dc, P, 'channel','auto');
    fprintf('OK extract_phase: disp std=%.2fmm, rangeBin=%d\n', std(disp)*1e3, ex.rangeBin);
catch e; fprintf('FAIL extract_phase: %s\n', e.message); exit(1); end

try
    [rate, br] = detect_breathing(disp, P.adc.frameRate, 'method','auto');
    fprintf('OK detect_breathing: rate=%.1fBPM (gt %.1f), conf=%.2f, apnea=%d\n', ...
        br.rateBPM, label.human(1).respRate*60, br.confidence, br.isApnea);
catch e; fprintf('FAIL detect_breathing: %s\n', e.message); exit(1); end

try
    [mf, mot] = detect_motion(dc, P, label.human(1).range_bin, 'useDoppler', true);
    fprintf('OK detect_motion: motionRatio=%.1f%%\n', sum(mf)/numel(mf)*100);
catch e; fprintf('FAIL detect_motion: %s\n', e.message); exit(1); end

try
    [hr, hrinfo] = detect_heart_rate(disp, P.adc.frameRate, 'respRate', rate);
    fprintf('OK detect_heart_rate: hr=%.1fBPM (gt %.1f)\n', hrinfo.rateBPM, label.human(1).hrRate*60);
catch e; fprintf('FAIL detect_heart_rate: %s\n', e.message); exit(1); end

try
    [clean, bl] = filter_blanket(disp, P.adc.frameRate, 'method','comb');
    fprintf('OK filter_blanket: blanketIndex=%.2f, hasBlanket=%d\n', bl.blanketIndex, bl.hasBlanket);
catch e; fprintf('FAIL filter_blanket: %s\n', e.message); exit(1); end

try
    scen_c = scenarios('curtain_interf');
    [dc_c, ~] = generate_radar_data(P, scen_c);
    [hbin, sci] = suppress_curtain(dc_c, P);
    fprintf('OK suppress_curtain: hbin=%d (%.2fm)\n', hbin, (hbin-1)*P.rangeRes);
catch e; fprintf('FAIL suppress_curtain: %s\n', e.message); exit(1); end

try
    scen_m = scenarios('multi_target');
    [dc_m, ~] = generate_radar_data(P, scen_m);
    [tgts, mt] = separate_multi_target(dc_m, P, 'method','mvdr');
    fprintf('OK separate_multi_target: %d targets\n', numel(tgts));
catch e; fprintf('FAIL separate_multi_target: %s\n', e.message); exit(1); end

try
    [state, res] = run_pipeline(dc, P, label);
    fprintf('OK run_pipeline: stage=%s, resp=%.1fBPM\n', state.sleepStage, state.respRate*60);
catch e; fprintf('FAIL run_pipeline: %s\n', e.message); exit(1); end

try
    result = struct('presence',present,'range',pinfo.range,'rangeBin',pinfo.rangeBin, ...
        'respRate',rate,'motionFrames',mf);
    m = evaluate_detection(result, label);
    fprintf('OK evaluate_detection: ');
    if isfield(m,'range_err_m'); fprintf('range_err=%.3fm ', m.range_err_m); end
    if isfield(m,'resp_err_bpm'); fprintf('resp_err=%.1fBPM ', m.resp_err_bpm); end
    if isfield(m,'motion_iou'); fprintf('motion_iou=%.2f', m.motion_iou); end
    fprintf('\n');
catch e; fprintf('FAIL evaluate_detection: %s\n', e.message); exit(1); end

try
    [S,F,T] = spectrogram_vital(disp, P.adc.frameRate, P.algo.respBand);
    fprintf('OK spectrogram_vital: %s\n', mat2str(size(S)));
catch e; fprintf('FAIL spectrogram_vital: %s\n', e.message); exit(1); end

try
    [RD, rAx2, dAx2] = range_doppler_map(dc(:,:,1,:), P);
    fprintf('OK range_doppler_map: %s\n', mat2str(size(RD)));
catch e; fprintf('FAIL range_doppler_map: %s\n', e.message); exit(1); end

fprintf('\n=== 全部模块通过验证 ===\n');
exit(0);

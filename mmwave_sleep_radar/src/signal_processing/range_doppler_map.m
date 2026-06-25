function [RD, rangeAxis, dopAxis] = range_doppler_map(dc_frame, P)
%RANGE_DOPPLER_MAP  对单帧数据做 Range-Doppler 二维 FFT
%
%   [RD, rangeAxis, dopAxis] = range_doppler_map(dc_frame, P)
%
%   输入:
%     dc_frame - 单帧数据 [Nsamples, Nchirp, nVirtual]
%     P        - radar_params 参数
%   输出:
%     RD        - Range-Doppler 能量谱 [Ns, Nc, nVirtual] (dB)
%     rangeAxis - 距离轴
%     dopAxis   - 速度轴
%
%   说明:
%     - 快时间 FFT -> 距离维
%     - 慢时间 FFT -> 速度维(Doppler)
%     - 静态人体/呼吸 -> 零多普勒 bin
%     - 体动事件 -> 多普勒展宽,用于体动检测
%     - 加 Hanning 窗降低旁瓣,提高动态范围

    Ns = P.adc.Nsamples;
    Nc = P.adc.Nchirp;
    w1 = hanning(Ns);
    w2 = hanning(Nc);

    % 加窗(用 reshape 广播,兼容 [Ns,Nc] / [Ns,Nc,Nv] / [Ns,Nc,1,Nv])
    sz = size(dc_frame);
    x = dc_frame .* reshape(w1, [Ns, ones(1, numel(sz)-1)]);          % 快时间窗
    x = x .* reshape(w2, [1, Nc, ones(1, max(numel(sz)-2,0))]);       % 慢时间窗

    % 二维 FFT
    RD = fftshift(fftshift(fft(fft(x,[],2),[],1), 2), 1);
    RD = 20*log10(abs(RD) + eps);

    rangeAxis = (0:Ns-1) * P.rangeRes;
    dopAxis = linspace(-1, 1, Nc) * P.velMax;   % 速度轴
end

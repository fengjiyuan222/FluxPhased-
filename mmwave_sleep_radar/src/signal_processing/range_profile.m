function [RP, rangeAxis, peakBin] = range_profile(dc, P)
%RANGE_PROFILE  对快时间维做 Range-FFT,得到距离-幅度谱
%
%   [RP, rangeAxis, peakBin] = range_profile(dc, P)
%
%   输入:
%     dc - 数据立方体 [Nsamples, Nchirp, Nframe, nVirtual]
%     P  - radar_params 参数
%   输出:
%     RP      - 距离谱幅度 [Nsamples, Nchirp, Nframe, nVirtual]
%               dim1 已变换为距离 bin
%     rangeAxis - 距离轴 = [0, rangeRes, 2*rangeRes, ...]
%     peakBin - 全局最大能量对应的距离 bin(粗略目标定位)
%
%   说明:
%     - 对快时间维(第1维)做 FFT,加 Hanning 窗降低旁瓣
%     - 取模平方得到能量谱,跨通道求和找峰值距离 bin
%     - 注意:对静态目标,距离 bin 峰值即目标位置;
%       但呼吸/心率信息在"相位",而非幅度,本函数仅做粗定位。

    Ns = P.adc.Nsamples;
    win = hanning(Ns);
    % 加窗 + FFT (沿第1维)
    RP = fftshift(fft(dc .* win, [], 1), 1);
    RP = abs(RP).^2;

    rangeAxis = (0:Ns-1) * P.rangeRes;

    % 跨通道+帧+chirp 求和找峰值 bin
    energy = squeeze(sum(sum(sum(RP,4),3),2));   % [Ns,1]
    [pk, peakBin] = max(energy);
end

function [targets, info] = separate_multi_target(dc, P, varargin)
%SEPARATE_MULTI_TARGET  多运动目标分离(利用 2T2R 角度)
%
%   [targets, info] = separate_multi_target(dc, P)
%   [targets, info] = separate_multi_target(dc, P, 'method', 'mvdr', 'maxTargets', 4)
%
%   输入:
%     dc - 数据立方体 [Ns,Nc,Nf,Nv]
%     P  - 参数
%     可选:
%       'method'    - 角度估计:'mvdr'(Capon,默认) / 'fft'
%       'maxTargets'- 最大目标数,默认 4
%       'rangeMin','rangeMax' - 距离搜索范围
%       'angleRange'- 角度搜索范围 [-60 60]
%
%   输出:
%     targets - 检测到的目标列表(结构体数组),每个含:
%       .rangeBin, .range, .angle, .respRate, .respConf, .dispBeam
%     info - 结构体:
%       .rangeBins  有目标能量的距离 bin 列表
%       .angleSpec  各 bin 的角度谱(元胞)
%       .angleAxis   角度轴(度)
%
%   原理(2T2R 优势):
%     4 虚拟天线形成线性阵列 -> 空间分辨
%     两个同距不同角的人 -> 距离 bin 相同但角度不同
%     FFT:简单但 4 天线分辨力差(~25度)
%     MVDR(Capon):超分辨,可分 ~10度间隔目标
%     对每个目标角度做波束形成 -> 分离各自生命体征信号
%
%   局限:4 天线角度分辨有限,近距离多目标仍具挑战,
%        实际产品可扩展天线数或结合多帧跟踪。

    opts = struct('method', 'mvdr', 'maxTargets', 4, ...
                  'rangeMin', 0.3, 'rangeMax', 3.5, 'angleRange', [-60 60]);
    opts = parse_kv(opts, varargin{:});

    Ns = P.adc.Nsamples;
    Nc = P.adc.Nchirp;
    Nf = size(dc, 3);
    Nv = size(dc, 4);
    fr = P.adc.frameRate;
    pos_v = [0 1 2 3] * P.rf.d_ant;

    binMin = max(1, floor(opts.rangeMin/P.rangeRes)+1);
    binMax = min(Ns, ceil(opts.rangeMax/P.rangeRes)+1);

    % Range-FFT
    win = hanning(Ns);
    X = fft(dc .* win, [], 1);     % [Ns,Nc,Nf,Nv]

    % 找有目标能量的距离 bin(去静态后)
    binEnergy = zeros(Ns,1);
    for b = binMin:binMax
        z = squeeze(mean(X(b,:,:,:), [2 4]));   % [Nf,1]
        z = z - mean(z);
        binEnergy(b) = sum(abs(z).^2);
    end
    % 取能量前 maxTargets 个 bin(需显著超局部背景)
    [sortedE, sortedIdx] = sort(binEnergy, 'descend');
    selBins = [];
    th = max(sortedE) * 0.05;
    for i = 1:opts.maxTargets
        if sortedE(i) < th; break; end
        b = sortedIdx(i);
        if b < binMin || b > binMax; continue; end
        selBins = [selBins; b];
    end

    % 角度搜索轴
    angGrid = opts.angleRange(1):2:opts.angleRange(2);
    steer = zeros(Nv, numel(angGrid));
    for ai = 1:numel(angGrid)
        steer(:,ai) = exp(1j*2*pi*pos_v*sin(deg2rad(angGrid(ai)))/P.rf.lambda);
    end

    targets = struct('rangeBin',{},'range',{},'angle',{}, ...
                     'respRate',{},'respConf',{},'dispBeam',{});
    angleSpec = cell(Ns,1);

    for bi = 1:numel(selBins)
        b = selBins(bi);
        % 该 bin 空间快拍 [Nf, Nv](跨 chirp 积累)
        x = squeeze(mean(X(b,:,:,:), 2)).';   % [Nv, Nf]
        % 去直流(静态杂波)
        x = x - mean(x, 2);
        % 空间协方差
        R = (x * x') / Nf;
        R = R + 1e-6 * eye(Nv);   % 正则化
        Rinv = inv(R);

        % 角度谱
        switch lower(opts.method)
            case "fft"
                % 零填充 FFT
                nfft_ang = 64;
                spec = abs(fftshift(fft(mean(x,2), nfft_ang))).^2;
                angGridFFT = asind((-(nfft_ang/2):(nfft_ang/2-1))/nfft_ang * P.rf.lambda/(2*P.rf.d_ant));
                angGridFFT(isnan(angGridFFT)) = 90;
                % 插值到统一角度网格
                spec = interp1(angGridFFT, spec, angGrid, 'linear', 0);
            case "mvdr"
                spec = zeros(size(angGrid));
                for ai = 1:numel(angGrid)
                    a = steer(:,ai);
                    spec(ai) = 1 / real(a' * Rinv * a);
                end
            otherwise
                error('未知 method');
        end
        angleSpec{b} = spec;

        % 找角度峰(至少间隔 10 度)
        [pk, loc] = findpeaks_local(spec, angGrid, 10, max(spec)*0.3);
        done = false;
        for pi = 1:min(numel(pk), 2)    % 每 bin 至多 2 个目标
            theta = loc(pi);
            % MVDR 波束形成(导向矢量必须为列向量 [Nv,1])
            a = exp(1j*2*pi*pos_v(:)*sin(deg2rad(theta))/P.rf.lambda);  % [Nv,1]
            w = (Rinv * a) / (a' * Rinv * a);                            % [Nv,1]
            y_beam = w' * x;            % [1, Nf]
            disp_beam = P.rf.lambda/(4*pi) * (unwrap(angle(y_beam)) - ...
                         mean(unwrap(angle(y_beam))));
            disp_beam = disp_beam(:);

            % 呼吸估计
            [rate, binfo] = detect_breathing(disp_beam, fr, 'minConf', 0);
            targets(end+1) = struct('rangeBin', b, ...
                'range', (b-1)*P.rangeRes, 'angle', theta, ...
                'respRate', rate, 'respConf', binfo.confidence, ...
                'dispBeam', disp_beam);
            if numel(targets) >= opts.maxTargets
                done = true; break;
            end
        end
        if done; break; end
    end

    info = struct();
    info.rangeBins = selBins;
    info.angleSpec = angleSpec;
    info.angleAxis = angGrid;
    info.method = opts.method;
end


function [pk, loc] = findpeaks_local(y, x, minSep, minH)
%FINDPEAKS_LOCAL  简单局部峰检测(最小间隔 minSep,最小高度 minH)
    pk = []; loc = [];
    n = numel(y);
    used = false(n,1);
    while true
        [v, i] = max(y);
        if v < minH; break; end
        pk = [pk; v];
        loc = [loc; x(i)];
        % 抑制邻域
        idx = abs(x - x(i)) <= minSep;
        y(idx) = -inf;
        if isempty(y) || all(~isfinite(y)); break; end
    end
end


function s = parse_kv(s, varargin)
    k = 1;
    while k <= numel(varargin)
        if isfield(s, varargin{k})
            s.(varargin{k}) = varargin{k+1};
            k = k + 2;
        else
            error('未知参数: %s', varargin{k});
        end
    end
end

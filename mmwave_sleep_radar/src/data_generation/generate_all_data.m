function generate_all_data(varargin)
%GENERATE_ALL_DATA  生成所有预定义场景的仿真数据并保存到 data/raw/
%   generate_all_data           生成全部场景
%   generate_all_data('basic_sleep','apnea')   仅生成指定场景
%
%   输出:每个场景保存为 data/raw/<场景名>.mat
%        包含变量 dc(数据立方体)、P(参数)、scenario、label

    P = radar_params();
    p = inputParser;
    addRequired(p, 'name', @ischar);
    % 默认场景列表
    all_scenes = {'basic_sleep','apnea','body_motion', ...
                  'curtain_interf','blanket_interf','multi_target', ...
                  'no_target','full_challenge'};
    if nargin == 0
        scenes = all_scenes;
    else
        scenes = varargin;
    end

    outdir = P.path.data;
    for i = 1:numel(scenes)
        name = scenes{i};
        fprintf('[%d/%d] 生成场景: %s ... ', i, numel(scenes), name);
        scen = scenarios(name);
        [dc, label] = generate_radar_data(P, scen);
        fname = fullfile(outdir, sprintf('%s.mat', name));
        save(fname, 'dc', 'P', 'scen', 'label', '-v7');
        fprintf('完成 (%s, dc size = %s)\n', scen.desc, mat2str(size(dc)));
    end
    fprintf('全部数据已保存至: %s\n', outdir);
end

function COVID_XRay_Online_App()
    % =====================================================================
    % AI-Based Anomaly Detection for COVID-19 in Chest X-Rays
    % Optimized specifically for MATLAB Online (Browser Viewport & Cloud Drive)
    % =====================================================================
    
    scriptDir = fileparts(mfilename('fullpath'));
    modelCandidates = { ...
        fullfile(pwd, 'covid_densenet121.onnx'), ...
        fullfile(scriptDir, 'covid_densenet121.onnx'), ...
        fullfile(scriptDir, '..', 'models', 'covid_densenet121.onnx')};
    onnxFile = '';
    for modelIdx = 1:numel(modelCandidates)
        if isfile(modelCandidates{modelIdx})
            onnxFile = modelCandidates{modelIdx};
            break;
        end
    end
    classes = ["COVID-19", "Normal", "Viral Pneumonia", "Lung Opacity"];
    
    % --- 1. Browser-Friendly Compact Window (980x580 with Auto-Scroll) ---
    fig = uifigure('Name', 'COVID-19 Chest X-Ray AI Detector (MATLAB Online)', ...
                   'Position', [20, 20, 980, 580], ...
                   'Color', [0.10 0.12 0.16], ...
                   'Scrollable', 'on');

    % Title Banner
    uilabel(fig, 'Text', 'AI-BASED CHEST X-RAY ANOMALY DETECTION & XAI', ...
            'Position', [20, 535, 580, 30], ...
            'FontSize', 16, 'FontWeight', 'bold', 'FontColor', [0.95 0.97 1.0]);

    % Upload Button (Selects from MATLAB Drive)
    uibutton(fig, 'push', ...
            'Text', '1. Select X-Ray Scan', ...
            'Position', [610, 533, 175, 34], ...
            'FontSize', 12, 'FontWeight', 'bold', ...
            'BackgroundColor', [0.0 0.48 0.80], 'FontColor', 'white', ...
            'ButtonPushedFcn', @(~,~) onUploadClicked());

    % Save Report Image Button (Saves to MATLAB Drive)
    uibutton(fig, 'push', ...
            'Text', '2. Save Snapshot', ...
            'Position', [795, 533, 165, 34], ...
            'FontSize', 12, 'FontWeight', 'bold', ...
            'BackgroundColor', [0.18 0.55 0.34], 'FontColor', 'white', ...
            'ButtonPushedFcn', @(~,~) onSaveSnapshot());

    % --- 2. Triple-Panel Visual Display ---
    axOrig = uiaxes(fig, 'Position', [20, 245, 295, 275], 'Color', 'black', 'XColor', 'none', 'YColor', 'none');
    title(axOrig, '1. Original X-Ray', 'Color', 'white', 'FontSize', 11);

    axClahe = uiaxes(fig, 'Position', [340, 245, 295, 275], 'Color', 'black', 'XColor', 'none', 'YColor', 'none');
    title(axClahe, '2. CLAHE Enhanced', 'Color', 'white', 'FontSize', 11);

    axGrad = uiaxes(fig, 'Position', [660, 245, 295, 275], 'Color', 'black', 'XColor', 'none', 'YColor', 'none');
    title(axGrad, '3. Grad-CAM Heatmap', 'Color', 'white', 'FontSize', 11);

    % Heatmap Opacity Slider
    uilabel(fig, 'Text', 'Heatmap Opacity:', ...
            'Position', [665, 215, 115, 20], 'FontColor', [0.85 0.85 0.85], 'FontWeight', 'bold', 'FontSize', 11);
    sldAlpha = uislider(fig, 'Position', [785, 224, 160, 3], ...
            'Limits', [0 1], 'Value', 0.45, ...
            'ValueChangedFcn', @(~,~) updateGradCAMView());

    % --- 3. Bottom Clinical Telemetry & Probability Panels ---
    pnlProbs = uipanel(fig, 'Title', 'Multi-Class Softmax Confidence (%)', ...
            'Position', [20, 15, 450, 190], ...
            'BackgroundColor', [0.15 0.18 0.23], 'ForegroundColor', 'white', 'FontSize', 12, 'FontWeight', 'bold');
    axProbs = uiaxes(pnlProbs, 'Position', [10, 8, 425, 150], ...
            'Color', [0.15 0.18 0.23], 'XColor', 'white', 'YColor', 'white', 'FontSize', 10);

    pnlDetails = uipanel(fig, 'Title', 'Explainable AI (XAI) Clinical Telemetry', ...
            'Position', [490, 15, 470, 190], ...
            'BackgroundColor', [0.15 0.18 0.23], 'ForegroundColor', 'white', 'FontSize', 12, 'FontWeight', 'bold');

    lblStatus = uilabel(pnlDetails, 'Text', 'Ready. Click "1. Select X-Ray Scan" to load from MATLAB Drive.', ...
            'Position', [15, 128, 440, 30], 'FontSize', 13, 'FontWeight', 'bold', 'FontColor', [0.4 0.8 1.0]);

    txtReport = uitextarea(pnlDetails, ...
            'Position', [15, 10, 440, 115], ...
            'Editable', 'off', 'FontSize', 11, ...
            'BackgroundColor', [0.09 0.11 0.14], 'FontColor', [0.92 0.92 0.92], ...
            'Value', {'Model File   : covid_densenet121.onnx (MATLAB Drive)', ...
                      'Pipeline     : 224x224 | CLAHE (8x8, Clip 0.01) | [0,1] Norm', ...
                      'Grad-CAM Node: MATLAB_Export_Model_1/relu_1/Relu', ...
                      'Tip: Upload X-ray images to the Files panel on the left first!'});

    % --- Internal State Variables ---
    net = [];
    targetFeatureLayer = '';
    cachedClaheRGB = [];
    cachedHeatmap = [];
    currentFileName = '';

    % =====================================================================
    % Callback 1: Select X-Ray from MATLAB Drive & Run AI Pipeline
    % =====================================================================
    function onUploadClicked()
        % Check if ONNX file was uploaded to MATLAB Online first
        if isempty(onnxFile) || ~isfile(onnxFile)
            [modelFile, modelPath] = uigetfile({'*.onnx', 'ONNX Model (*.onnx)'}, ...
                'Select covid_densenet121.onnx');
            if isequal(modelFile, 0)
                uialert(fig, 'The ONNX model was not selected.', 'Model Required');
                return;
            end
            onnxFile = fullfile(modelPath, modelFile);
        end

        [file, path] = uigetfile({'*.png;*.jpg;*.jpeg;*.bmp', 'X-Ray Images (*.png, *.jpg, *.jpeg)'}, ...
                                 'Select an X-Ray from MATLAB Drive');
        if isequal(file, 0)
            return;
        end
        currentFileName = file;
        
        % Load ONNX Network on first run
        if isempty(net)
            d = uiprogressdlg(fig, 'Title', 'Loading AI Model', ...
                              'Message', 'Loading covid_densenet121.onnx in MATLAB Online...', 'Indeterminate', 'on');
            try
                net = importNetworkFromONNX(onnxFile, 'InputDataFormats', 'BSSC', 'OutputDataFormats', 'BC');
                targetFeatureLayer = matchExactONNXFeatureLayer(net);
            catch ME
                close(d);
                uialert(fig, ['ONNX Load Error: ' ME.message], 'Model Error');
                return;
            end
            close(d);
        end

        % 1. Read Image & Non-X-Ray Color Check
        dProc = uiprogressdlg(fig, 'Title', 'Analyzing Scan', ...
                              'Message', 'Running CLAHE, DenseNet-121 & Grad-CAM...', 'Indeterminate', 'on');
        try
            rawImg = imread(fullfile(path, file));
            if size(rawImg, 3) == 3
                colorDiff = mean(abs(double(rawImg(:,:,1)) - double(rawImg(:,:,2))), 'all');
                if colorDiff > 15
                    uialert(fig, 'This image has high color variance and may not be a chest X-ray.', 'Image Warning', 'Icon', 'warning');
                end
                grayImg = rgb2gray(rawImg);
            else
                grayImg = rawImg;
            end

            % 2. Preprocessing Parity with Google Colab
            resizedGray = imresize(grayImg, [224, 224]);
            claheGray = adapthisteq(resizedGray, 'NumTiles', [8 8], 'ClipLimit', 0.01);
            
            claheRGB = repmat(claheGray, [1, 1, 3]);
            cachedClaheRGB = double(claheRGB) / 255.0;
            inputTensor = single(cachedClaheRGB);

            % 3. Forward Inference Pass
            dlX = dlarray(inputTensor, 'SSCB');
            dlProbs = predict(net, dlX);
            probs = double(extractdata(dlProbs));
            probs = probs(:)';

            if abs(sum(probs) - 1.0) > 0.05
                probs = exp(probs) ./ sum(exp(probs));
            end

            [maxProb, predIdx] = max(probs);
            predClass = classes(predIdx);

            % 4. Compute Grad-CAM Heatmap (With Squeeze-Safe Fallback)
            try
                scoreLayerName = net.OutputNames{1};
                rawMap = gradCAM(net, dlX, predIdx, ...
                                 'FeatureLayer', targetFeatureLayer, ...
                                 'ReductionLayer', scoreLayerName);
                rawMap = double(extractdata(rawMap));
            catch
                featActivations = forward(net, dlX, 'Outputs', targetFeatureLayer);
                featData = double(extractdata(featActivations));
                if size(featData, 3) > 16
                    rawMap = mean(featData, 3);
                else
                    rawMap = squeeze(mean(featData, 1));
                end
            end

            rawMap = max(rawMap, 0);
            if max(rawMap(:)) > 0
                rawMap = rawMap / max(rawMap(:));
            end
            cachedHeatmap = imresize(rawMap, [224, 224]);

            % 5. Update Images
            imshow(resizedGray, 'Parent', axOrig);
            title(axOrig, sprintf('1. Raw (%s)', file), 'Color', 'white', 'FontSize', 10, 'Interpreter', 'none');

            imshow(claheGray, 'Parent', axClahe);
            title(axClahe, '2. CLAHE Enhanced', 'Color', 'white', 'FontSize', 11);

            updateGradCAMView();

            % 6. Update Horizontal Bar Chart
            barh(axProbs, categorical(classes, classes), probs * 100, 'FaceColor', [0.0 0.60 0.90]);
            xlim(axProbs, [0 100]);
            xlabel(axProbs, 'Confidence (%)', 'Color', 'white');
            grid(axProbs, 'on');
            axProbs.Color = [0.15 0.18 0.23];
            axProbs.XColor = 'white';
            axProbs.YColor = 'white';

            % 7. Compute Clinical Telemetry Breakdown
            [regionStr, opacityRatio, severityStr] = analyzeHeatmapTelemetry(cachedHeatmap);

            if predClass == "Normal"
                lblStatus.Text = sprintf('DIAGNOSIS: NORMAL LUNG (%.1f%% Confidence)', maxProb * 100);
                lblStatus.FontColor = [0.25 0.92 0.45];
            elseif predClass == "COVID-19"
                lblStatus.Text = sprintf('ALERT: COVID-19 DETECTED (%.1f%% Confidence)', maxProb * 100);
                lblStatus.FontColor = [1.0 0.30 0.30];
            else
                lblStatus.Text = sprintf('DETECTED: %s (%.1f%% Confidence)', upper(predClass), maxProb * 100);
                lblStatus.FontColor = [1.0 0.75 0.20];
            end

            txtReport.Value = {
                sprintf('File: %s | Prediction: %s (%.2f%%)', currentFileName, predClass, maxProb * 100), ...
                sprintf('Probs -> COVID: %.1f%% | Normal: %.1f%% | Viral: %.1f%% | Opacity: %.1f%%', ...
                        probs(1)*100, probs(2)*100, probs(3)*100, probs(4)*100), ...
                sprintf('Primary Anomaly Zone : %s', regionStr), ...
                sprintf('Lung Opacity Ratio   : %.1f%% active area (%s)', opacityRatio, severityStr), ...
                sprintf('ONNX Feature Layer   : %s', targetFeatureLayer)
            };
        catch ME
            close(dProc);
            uialert(fig, ['Processing Error: ' ME.message], 'Error');
            return;
        end
        close(dProc);
    end

    % =====================================================================
    % Callback 2: Save Snapshot Directly to MATLAB Drive
    % =====================================================================
    function onSaveSnapshot()
        if isempty(cachedHeatmap)
            uialert(fig, 'Please analyze an X-ray scan first!', 'No Scan Loaded');
            return;
        end
        outFile = sprintf('XRay_Report_%s.png', datestr(now, 'HHMMSS'));
        exportapp(fig, outFile);
        uialert(fig, sprintf('Saved "%s" to your MATLAB Online Files panel!\nRight-click it in the left panel and select Download.', outFile), 'Snapshot Saved', 'Icon', 'success');
    end

    % =====================================================================
    % Helper: Blend Grad-CAM Jet Colormap with CLAHE Scan
    % =====================================================================
    function updateGradCAMView()
        if isempty(cachedClaheRGB) || isempty(cachedHeatmap)
            return;
        end
        alpha = sldAlpha.Value;
        cmap = jet(256);
        heatIdx = round(cachedHeatmap * 255) + 1;
        heatRGB = ind2rgb(heatIdx, cmap);
        
        blended = (1 - alpha) * cachedClaheRGB + alpha * heatRGB;
        imshow(blended, 'Parent', axGrad);
        title(axGrad, '3. Grad-CAM Heatmap', 'Color', 'white', 'FontSize', 11);
    end

    % =====================================================================
    % Helper: Match Exact Node Names from Your covid_densenet121.onnx File
    % =====================================================================
    function layerName = matchExactONNXFeatureLayer(dlnet)
        allNames = {dlnet.Layers.Name};
        for i = numel(allNames):-1:1
            if contains(allNames{i}, 'relu_1_Relu') || endsWith(allNames{i}, 'relu_1')
                layerName = allNames{i};
                return;
            end
        end
        for i = numel(allNames):-1:1
            if contains(allNames{i}, 'conv5_block16_concat')
                layerName = allNames{i};
                return;
            end
        end
        for i = numel(allNames):-1:1
            if contains(allNames{i}, 'gap_layer') && i > 1
                layerName = allNames{i-1};
                return;
            end
        end
        layerName = allNames{end-6};
    end

    % =====================================================================
    % Helper: Calculate Lung Quadrant & Severity Ratio
    % =====================================================================
    function [regionStr, opacityRatio, severityStr] = analyzeHeatmapTelemetry(hmap)
        activeMask = hmap > 0.60;
        opacityRatio = (nnz(activeMask) / numel(hmap)) * 100;

        if opacityRatio < 8
            severityStr = 'Mild / Focal Involvement';
        elseif opacityRatio < 22
            severityStr = 'Moderate Regional Involvement';
        else
            severityStr = 'Severe / Diffuse Involvement';
        end

        [rows, cols] = find(activeMask);
        if isempty(rows)
            regionStr = 'Diffuse / No Peak Focal Anomaly';
            return;
        end
        
        vertPos = 'Upper';
        if mean(rows) > 112
            vertPos = 'Lower';
        end

        horizPos = 'Right Lung Lobe (Image Left)';
        if mean(cols) > 112
            horizPos = 'Left Lung Lobe (Image Right)';
        end

        regionStr = sprintf('%s %s', vertPos, horizPos);
    end
end

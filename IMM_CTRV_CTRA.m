clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-2;
q_meas = 0.000320; % Try 0.000319 
% IF YOU CAN MAKE A SENSOR THIS ACCURATE... YER A WIZARD, HARRY! WHAT YA
% NEED A RADAR FOR? AVADA KADAVRA OR SOMETHING!

%% 1. 60-Second A2A Missile Simulator
t_sim = 0:dt:60;
len = length(t_sim);
x_true = zeros(1, len);
y_true = zeros(1, len);
vx = 0; vy = 0; % Start at rest
theta = pi/4;   % Launch angle
v = 0; 
a_true = zeros(1, len);

for i = 2:len
    t = t_sim(i);
    
    % Phase 1: 0-5s (Increasing acceleration phase)
    if t <= 5
        omega = 0; 
        a_true(i) = a_true(i-1) + 20*dt;
        v = v + (a_true(i))*dt; 
    % Phase 2: 5-10s (Constant acceleration phase)
    elseif t > 5 && t <= 10
        a_true(i) = a_true(i-1);
        v = v + (a_true(i))*dt;
        omega = 0;
    % Phase 3: 10-15s (Decreasing acceleration phase)
    elseif t > 10 && t <= 15
        a_true(i) = a_true(i-1) - 20*dt;
        v = v + (a_true(i))*dt;
        omega = 0;
    % Phase 4: 15-30s (Intercept Maneuver - turn keeps getting sharper)
    elseif t > 15 && t <= 30
        omega = deg2rad(10 + t);
    % Phase 5: 30-45s (Snap-back Evasion - opposite turn, gets sharper)
    elseif t > 30 && t <= 45
        omega = deg2rad(10 - t);
    % Phase 6: 45-60s (Terminal Weaving - Sine wave of turn rate)
    else
        omega = deg2rad(20 * sin(2*pi*0.25*t)); 
    end
    
    % Integration
    theta = theta + omega*dt;
    vx = v*cos(theta);
    vy = v*sin(theta);
    x_true(i) = x_true(i-1) + vx*dt;
    y_true(i) = y_true(i-1) + vy*dt;
end
data_true.t = t_sim; data_true.x = x_true; data_true.y = y_true;

%% 2. MONTE CARLO SETUP
seed_list = [4, 9, 15, 17, 33, 47, 69, 74, 94, 96, 103, 225, 404, 500, 6969, 8008];
num_seeds = length(seed_list);

% Pre-allocate storage for statistical aggregation
err_all = zeros(num_seeds, len);
a_est_all = zeros(num_seeds, len);
omega_est_all = zeros(num_seeds, len);
x_est_all = zeros(num_seeds, len);
y_est_all = zeros(num_seeds, len);
prob_ctrv_all = zeros(num_seeds, len);
prob_ctra_all = zeros(num_seeds, len);

disp('Starting Non-Linear IMM Monte Carlo Simulation...');

for iter = 1:num_seeds
    fprintf('Running seed %d of %d...\n', iter, num_seeds);
    rng(seed_list(iter));
    measurements = [data_true.x; data_true.y] + q_meas*randn(2, len); 
    
    % IMM Markov Chain setup
    TPM = [0.95, 0.05; 0.05, 0.95]; 
    cpm = [0.5; 0.5]; % MUST BE RESET EVERY ITERATION
    
    % Common Initial States
    x_init = [measurements(1,1); measurements(2,1); 0; pi/4; 0; 0];
    P_init = diag([5, 5, 10, 5, 10, 20]); 
    x1 = x_init; x2 = x_init;
    P1 = P_init; P2 = P_init;
    
    % --- THE MASTER TUNE ---
    % Model 1: CTRV (Forces a=0)
    Q1 = diag([1e-6, 1e-6, 1e-6, 1e-6, 1.0, 0.0]); 
    
    % Model 2: CTRA (Standard dynamics)
    Q2 = diag([1e-6, 1e-6, 1e-6, 1e-6, 1.0, 50.0]); 
    
    H = [1 0 0 0 0 0; 0 1 0 0 0 0];
    R = q_meas^2 * eye(2);
    
    x_history = zeros(6, len);
    prob_history = zeros(2, len);
    
    %% 3. THE NON-LINEAR IMM LOOP
    for k = 2:len
        y = measurements(:,k);
        
        % --- 1. IMM MIXING ---
        fpm = TPM' * cpm; 
        M = zeros(2, 2);
        M(1,1) = TPM(1,1)*cpm(1)/fpm(1); M(2,1) = TPM(2,1)*cpm(2)/fpm(1); 
        M(1,2) = TPM(1,2)*cpm(1)/fpm(2); M(2,2) = TPM(2,2)*cpm(2)/fpm(2); 
        
        xm1 = M(1,1)*x1 + M(2,1)*x2; 
        xm2 = M(1,2)*x1 + M(2,2)*x2; 
        P_m1 = M(1,1)*(P1 + (x1-xm1)*(x1-xm1)') + M(2,1)*(P2 + (x2-xm1)*(x2-xm1)'); 
        P_m2 = M(1,2)*(P1 + (x1-xm2)*(x1-xm2)') + M(2,2)*(P2 + (x2-xm2)*(x2-xm2)'); 
        
        % --- 2. MODEL 1: CTRV EKF (Forces a = 0) ---
        pos_x = xm1(1); pos_y = xm1(2); 
        v = xm1(3); theta = xm1(4); omega = xm1(5);
        theta_new = theta + omega*dt;
        
        F1 = eye(6);
        F1(6,6) = 0; % Mathematically lobotomize acceleration
        
        if abs(omega) > 1e-4
            x_pred1 = pos_x + (v/omega)*(sin(theta_new) - sin(theta));
            y_pred1 = pos_y + (v/omega)*(-cos(theta_new) + cos(theta));
            
            F1(1,3) = (sin(theta_new) - sin(theta)) / omega;
            F1(1,4) = (v/omega) * (cos(theta_new) - cos(theta));
            F1(1,5) = (v*dt*cos(theta_new))/omega - (v*(sin(theta_new) - sin(theta)))/(omega^2);
            F1(2,3) = (-cos(theta_new) + cos(theta)) / omega;
            F1(2,4) = (v/omega) * (sin(theta_new) - sin(theta));
            F1(2,5) = (v*dt*sin(theta_new))/omega - (v*(-cos(theta_new) + cos(theta)))/(omega^2);
            F1(4,5) = dt; 
        else
            x_pred1 = pos_x + v*cos(theta)*dt;
            y_pred1 = pos_y + v*sin(theta)*dt;
            
            F1(1,3) = cos(theta)*dt;
            F1(1,4) = -v*sin(theta)*dt;
            F1(1,5) = -0.5 * v * dt^2 * sin(theta);
            F1(2,3) = sin(theta)*dt;
            F1(2,4) = v*cos(theta)*dt;
            F1(2,5) = 0.5 * v * dt^2 * cos(theta);  
            F1(4,5) = dt; 
        end
        
        state_pred1 = [x_pred1; y_pred1; v; theta_new; omega; 0]; % Force a=0
        P_pred1 = F1 * P_m1 * F1' + Q1;
        z1 = y - H * state_pred1;
        S1 = H * P_pred1 * H' + R;
        K1 = P_pred1 * H' / S1;
        x1 = state_pred1 + K1 * z1;
        P1 = (eye(6) - K1 * H) * P_pred1;
        
        % --- 3. MODEL 2: CTRA EKF ---
        pos_x = xm2(1); pos_y = xm2(2); 
        v = xm2(3); theta = xm2(4); omega = xm2(5); a = xm2(6);
        theta_new = theta + omega*dt;
        
        F2 = eye(6);
        
        if abs(omega) > 1e-4
            x_pred2 = pos_x + ((v + a*dt)/omega)*sin(theta_new) - (v/omega)*sin(theta) + (a/(omega^2))*(cos(theta_new) - cos(theta));
            y_pred2 = pos_y - ((v + a*dt)/omega)*cos(theta_new) + (v/omega)*cos(theta) + (a/(omega^2))*(sin(theta_new) - sin(theta));
            
            F2(1,3) = (sin(theta_new) - sin(theta)) / omega;
            F2(1,4) = ((v + a*dt)/omega)*cos(theta_new) - (v/omega)*cos(theta) - (a/(omega^2))*(sin(theta_new) - sin(theta));
            df1_dw = (omega*dt*cos(theta_new) - (sin(theta_new) - sin(theta))) / (omega^2);
            df2_dw = (dt^2*cos(theta_new))/omega - (2*dt*sin(theta_new))/(omega^2) - (2*(cos(theta_new) - cos(theta)))/(omega^3);
            F2(1,5) = v * df1_dw + a * df2_dw;
            F2(1,6) = (dt*sin(theta_new))/omega + (cos(theta_new) - cos(theta))/(omega^2);
            F2(2,3) = -(cos(theta_new) - cos(theta)) / omega;
            F2(2,4) = ((v + a*dt)/omega)*sin(theta_new) - (v/omega)*sin(theta) + (a/(omega^2))*(cos(theta_new) - cos(theta));
            dg1_dw = (omega*dt*sin(theta_new) + (cos(theta_new) - cos(theta))) / (omega^2);
            dg2_dw = (dt^2*sin(theta_new))/omega + (2*dt*cos(theta_new))/(omega^2) - (2*(sin(theta_new) - sin(theta)))/(omega^3);
            F2(2,5) = v * dg1_dw + a * dg2_dw;
            F2(2,6) = -(dt*cos(theta_new))/omega + (sin(theta_new) - sin(theta))/(omega^2);
            F2(3,6) = dt;
            F2(4,5) = dt;
        else
            x_pred2 = pos_x + v*dt*cos(theta) + 0.5*a*dt^2*cos(theta);
            y_pred2 = pos_y + v*dt*sin(theta) + 0.5*a*dt^2*sin(theta);
            
            F2(1,3) = dt*cos(theta);
            F2(1,4) = -(v*dt + 0.5*a*dt^2)*sin(theta);
            F2(1,5) = -0.5 * v * dt^2 * sin(theta); 
            F2(1,6) = 0.5*dt^2*cos(theta);
            F2(2,3) = dt*sin(theta);
            F2(2,4) = (v*dt + 0.5*a*dt^2)*cos(theta);
            F2(2,5) = 0.5 * v * dt^2 * cos(theta);  
            F2(2,6) = 0.5*dt^2*sin(theta);
            F2(3,6) = dt;
            F2(4,5) = dt;
        end
        
        state_pred2 = [x_pred2; y_pred2; v + a*dt; theta_new; omega; a];
        P_pred2 = F2 * P_m2 * F2' + Q2;
        z2 = y - H * state_pred2;
        S2 = H * P_pred2 * H' + R;
        K2 = P_pred2 * H' / S2;
        x2 = state_pred2 + K2 * z2;
        P2 = (eye(6) - K2 * H) * P_pred2;
        
        % --- 4. LIKELIHOOD & PROBABILITY UPDATE ---
        logL1 = -0.5*(log(det(2*pi*S1)) + z1'*(S1\z1)); 
        logL2 = -0.5*(log(det(2*pi*S2)) + z2'*(S2\z2)); 
        
        % Floor to prevent underflow 
        logL1 = max(logL1, -2000);
        logL2 = max(logL2, -2000);
        
        maxLog = max(logL1, logL2); 
        L = [exp(logL1 - maxLog); exp(logL2 - maxLog)];
        
        cpm = L .* (TPM' * cpm); 
        cpm = cpm / sum(cpm); 
        
        x_history(:,k) = cpm(1)*x1 + cpm(2)*x2;
        prob_history(:,k) = cpm;
    end
    
    % Store the results of this iteration
    err_all(iter, :) = sqrt((data_true.x - x_history(1,:)).^2 + (data_true.y - x_history(2,:)).^2);
    x_est_all(iter, :) = x_history(1,:);
    y_est_all(iter, :) = x_history(2,:);
    a_est_all(iter, :) = x_history(6,:);
    omega_est_all(iter, :) = rad2deg(x_history(5,:));
    prob_ctrv_all(iter, :) = prob_history(1,:);
    prob_ctra_all(iter, :) = prob_history(2,:);
end

disp('Simulation Complete. Generating statistical plots...');

%% 3. STATISTICAL AGGREGATION
err_rms = sqrt(mean(err_all.^2, 1));
err_std = std(err_all, 0, 1);
a_mean = mean(a_est_all, 1);
a_std = std(a_est_all, 0, 1);
omega_mean = mean(omega_est_all, 1);
omega_std = std(omega_est_all, 0, 1);
prob_ctrv_mean = mean(prob_ctrv_all, 1);
prob_ctra_mean = mean(prob_ctra_all, 1);

t_fill = [data_true.t, fliplr(data_true.t)];

%% 4. VISUALIZATION
figure('Name', 'Non-Linear IMM Arena (CTRV vs CTRA)', 'Position', [100, 100, 1200, 500]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 2); hold on;
for iter = 1:num_seeds
    plot(x_est_all(iter,:), y_est_all(iter,:), 'b-', 'LineWidth', 0.5, 'Color', [0 0 1 0.3]);
end
legend('True Flight Path', 'IMM Iterations');
title('Overlay of 16 Monte Carlo Tracks'); axis equal; grid on;

subplot(1,2,2);
fill(t_fill, [err_rms + err_std, fliplr(max(0, err_rms - err_std))], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, err_rms, 'b-', 'LineWidth', 2);
legend('\pm 1 Std Dev', 'RMS Error');
title('Statistical Tracking Error Profile'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;

figure('Name', 'IMM Internal Brain Diagnostics (Monte Carlo Aggregated)', 'Position', [150, 150, 1200, 700]);
subplot(3,1,1);
plot(data_true.t, prob_ctrv_mean, 'b', 'LineWidth', 2); hold on;
plot(data_true.t, prob_ctra_mean, 'r', 'LineWidth', 2);
legend('CTRV (Constant Velocity)', 'CTRA (Accelerating)');
title('Mean Non-Linear Model Probabilities'); xlabel('Time (s)'); ylabel('Probability'); grid on;

subplot(3,1,2);
fill(t_fill, [a_mean + a_std, fliplr(a_mean - a_std)], 'm', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, a_mean, 'm-', 'LineWidth', 2); hold on;
plot(data_true.t, a_true, 'k-', 'LineWidth', 2);
legend('\pm 1 Std Dev', 'Estimated a', 'True a', 'Location', 'Best');
title('Estimated Linear Acceleration (a)'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;

subplot(3,1,3);
fill(t_fill, [omega_mean + omega_std, fliplr(omega_mean - omega_std)], 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, omega_mean, 'g-', 'LineWidth', 2);
title('Estimated Turn Rate (\omega)'); xlabel('Time (s)'); ylabel('deg/s'); grid on;
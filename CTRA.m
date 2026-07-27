clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-2;
q_meas = 0.196; % Try 0.196 and see the magic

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
    
    % Phase 1: 0-5s (Increasing acceleration phase to test limits of CTRA model)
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

disp('Starting CTRA Monte Carlo Simulation...');

for iter = 1:num_seeds
    fprintf('Running seed %d of %d...\n', iter, num_seeds);
    rng(seed_list(iter));
    measurements = [data_true.x; data_true.y] + q_meas*randn(2, len); 
    
    % CTRA EKF DEFINITIONS[cite: 1]
    x_state = [measurements(1,1); measurements(2,1); 0; pi/4; 0; 0];  
    P = diag([5, 5, 10, 5, 10, 20]); 
    Q = diag([0.2, 0.2, 0.4, 0.2, 0.4, 0.8]); 
    H = [1 0 0 0 0 0; 0 1 0 0 0 0];
    R = q_meas^2 * eye(2);
    
    x_history = zeros(6, len);
    
    % THE CTRA EKF LOOP[cite: 1]
    for k = 2:len
        y = measurements(:,k);
        pos_x = x_state(1); pos_y = x_state(2); 
        v = x_state(3); 
        theta = x_state(4); 
        omega = x_state(5); 
        a = x_state(6);
        
        theta_new = theta + omega*dt;
        F = eye(6);
        
        if abs(omega) > 1e-4
            x_pred = pos_x + ((v + a*dt)/omega)*sin(theta_new) - (v/omega)*sin(theta) + (a/(omega^2))*(cos(theta_new) - cos(theta));
            y_pred = pos_y - ((v + a*dt)/omega)*cos(theta_new) + (v/omega)*cos(theta) + (a/(omega^2))*(sin(theta_new) - sin(theta));
            
            F(1,3) = (sin(theta_new) - sin(theta)) / omega;
            F(1,4) = ((v + a*dt)/omega)*cos(theta_new) - (v/omega)*cos(theta) - (a/(omega^2))*(sin(theta_new) - sin(theta));
            df1_dw = (omega*dt*cos(theta_new) - (sin(theta_new) - sin(theta))) / (omega^2);
            df2_dw = (dt^2*cos(theta_new))/omega - (2*dt*sin(theta_new))/(omega^2) - (2*(cos(theta_new) - cos(theta)))/(omega^3);
            F(1,5) = v * df1_dw + a * df2_dw;
            F(1,6) = (dt*sin(theta_new))/omega + (cos(theta_new) - cos(theta))/(omega^2);
            F(2,3) = -(cos(theta_new) - cos(theta)) / omega;
            F(2,4) = ((v + a*dt)/omega)*sin(theta_new) - (v/omega)*sin(theta) + (a/(omega^2))*(cos(theta_new) - cos(theta));
            dg1_dw = (omega*dt*sin(theta_new) + (cos(theta_new) - cos(theta))) / (omega^2);
            dg2_dw = (dt^2*sin(theta_new))/omega + (2*dt*cos(theta_new))/(omega^2) - (2*(sin(theta_new) - sin(theta)))/(omega^3);
            F(2,5) = v * dg1_dw + a * dg2_dw;
            F(2,6) = -(dt*cos(theta_new))/omega + (sin(theta_new) - sin(theta))/(omega^2);
            F(3,6) = dt;
            F(4,5) = dt;
        else
            x_pred = pos_x + v*dt*cos(theta) + 0.5*a*dt^2*cos(theta);
            y_pred = pos_y + v*dt*sin(theta) + 0.5*a*dt^2*sin(theta);
            
            F(1,3) = dt*cos(theta);
            F(1,4) = -(v*dt + 0.5*a*dt^2)*sin(theta);
            F(1,5) = -0.5 * v * dt^2 * sin(theta); 
            F(1,6) = 0.5*dt^2*cos(theta);
            F(2,3) = dt*sin(theta);
            F(2,4) = (v*dt + 0.5*a*dt^2)*cos(theta);
            F(2,5) = 0.5 * v * dt^2 * cos(theta);  
            F(2,6) = 0.5*dt^2*sin(theta);
            F(3,6) = dt;
            F(4,5) = dt;
        end
        
        state_pred = [x_pred; y_pred; v + a*dt; theta_new; omega; a];
        
        P_pred = F * P * F' + Q;
        z = y - H * state_pred;
        S = H * P_pred * H' + R;
        K = P_pred * H' / S;
        
        x_state = state_pred + K * z;
        P = (eye(6) - K * H) * P_pred;
        
        x_history(:,k) = x_state;
    end
    
    % Store the results of this iteration
    err_all(iter, :) = sqrt((data_true.x - x_history(1,:)).^2 + (data_true.y - x_history(2,:)).^2);
    x_est_all(iter, :) = x_history(1,:);
    y_est_all(iter, :) = x_history(2,:);
    a_est_all(iter, :) = x_history(6,:);
    omega_est_all(iter, :) = rad2deg(x_history(5,:));
end
disp('Simulation Complete. Generating statistical plots...');

%% 3. STATISTICAL AGGREGATION
err_rms = sqrt(mean(err_all.^2, 1));
err_std = std(err_all, 0, 1);

a_mean = mean(a_est_all, 1);
a_std = std(a_est_all, 0, 1);

omega_mean = mean(omega_est_all, 1);
omega_std = std(omega_est_all, 0, 1);

t_fill = [data_true.t, fliplr(data_true.t)];

%% 4. VISUALIZATION
figure('Name', 'CTRA Monte Carlo: Tracking & Error', 'Position', [100, 100, 1200, 500]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 2); hold on;
for iter = 1:num_seeds
    plot(x_est_all(iter,:), y_est_all(iter,:), 'b-', 'LineWidth', 0.5, 'Color', [0 0 1 0.3]);
end
legend('True Flight Path', 'EKF Iterations');
title('Overlay of 10 Monte Carlo Tracks'); axis equal; grid on;

subplot(1,2,2);
fill(t_fill, [err_rms + err_std, fliplr(max(0, err_rms - err_std))], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, err_rms, 'b-', 'LineWidth', 2);
legend('\pm 1 Std Dev', 'RMS Error');
title('Statistical Tracking Error Profile'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;

figure('Name', 'CTRA Monte Carlo: Physics Diagnostics', 'Position', [150, 150, 1200, 500]);
subplot(2,1,1);
fill(t_fill, [a_mean + a_std, fliplr(a_mean - a_std)], 'm', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, a_mean, 'm-', 'LineWidth', 2);
hold on;
plot(data_true.t, a_true, 'k-', 'LineWidth', 2);
title('Estimated Linear Acceleration (a)'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;

subplot(2,1,2);
fill(t_fill, [omega_mean + omega_std, fliplr(omega_mean - omega_std)], 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, omega_mean, 'g-', 'LineWidth', 2);
title('Estimated Turn Rate (\omega)'); xlabel('Time (s)'); ylabel('deg/s'); grid on;
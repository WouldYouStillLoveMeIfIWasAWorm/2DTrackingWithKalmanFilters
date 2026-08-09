clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-2;
q_meas = 0.324; % Try 0.323, it suddenly gets fixed

%% 1. 60-Second A2A Missile Simulator
t_sim = 0:dt:60;
len = length(t_sim);
x_true = zeros(1, len);
y_true = zeros(1, len);
vx_true = 0; vy_true = 0; % Start at rest
theta = pi/4;   % Launch angle
v_true = zeros(1, len); 

for i = 2:len
    t = t_sim(i);
    
    % Phase 1: 0-10s (Boost Phase - constant acceleration to test the limits of CTRV model)
    if t <= 10
        omega = 0;
        v_true(i) = v_true(i-1) + 10*dt; 
    % Phase 2: 10-20s (Coasting straight line)
    elseif t > 10 && t <= 20
        omega = 0;
        v_true(i) = v_true(i-1);
    % Phase 3: 20-30s (Intercept Maneuver - turn keeps getting sharper)
    elseif t > 20 && t <= 30
        omega = deg2rad(10 + t);
        v_true(i) = v_true(i-1);
    % Phase 4: 30-40s (Snap-back Evasion - opposite turn, gets sharper)
    elseif t > 30 && t <= 40
        omega = deg2rad(10 - t);
        v_true(i) = v_true(i-1);
    % Phase 5: 40-60s (Terminal Weaving - Sine wave of turn rate one in four seconds)
    else
        omega = deg2rad(20 * sin(2*pi*0.25*t)); 
        v_true(i) = v_true(i-1);
    end
    
    % Integration
    theta = theta + omega*dt;
    vx_true = v_true(i)*cos(theta);
    vy_true = v_true(i)*sin(theta);
    x_true(i) = x_true(i-1) + vx_true*dt;
    y_true(i) = y_true(i-1) + vy_true*dt;
end
data_true.t = t_sim; data_true.x = x_true; data_true.y = y_true;

%% 2. MONTE CARLO SETUP
seed_list = [4, 9, 15, 17, 33, 47, 69, 74, 94, 96, 103, 225, 404, 500, 6969, 8008];
num_seeds = length(seed_list);

% Pre-allocate storage for statistical aggregation
err_all = zeros(num_seeds, len);
v_est_all = zeros(num_seeds, len);
omega_est_all = zeros(num_seeds, len);
x_est_all = zeros(num_seeds, len);
y_est_all = zeros(num_seeds, len);

disp('Starting CTRV Monte Carlo Simulation...');

for iter = 1:num_seeds
    fprintf('Running seed %d of %d...\n', iter, num_seeds);
    rng(seed_list(iter));
    measurements = [data_true.x; data_true.y] + q_meas*randn(2, len); 
    
    % CTRV EKF DEFINITIONS[cite: 2]
    x_state = [measurements(1,1); measurements(2,1); 0; pi/4; 0];  
    P = diag([5, 5, 10, 5, 10]); 
    Q = diag([0.2, 0.2, 0.4, 0.2, 0.4]); 
    H = [1 0 0 0 0; 0 1 0 0 0];
    R = q_meas^2 * eye(2);
    
    x_history = zeros(5, len);

    % THE CTRV EKF LOOP[cite: 2]
    for k = 2:len
        y = measurements(:,k);
        pos_x = x_state(1); pos_y = x_state(2); 
        v = x_state(3); 
        theta = x_state(4); 
        omega = x_state(5);
        
        theta_new = theta + omega*dt;
        F = eye(5);

        if abs(omega) > 1e-4
            x_pred = pos_x + (v/omega)*(sin(theta_new) - sin(theta));
            y_pred = pos_y + (v/omega)*(-cos(theta_new) + cos(theta));
            
            F(1,3) = (sin(theta_new) - sin(theta)) / omega;
            F(1,4) = (v/omega) * (cos(theta_new) - cos(theta));
            F(1,5) = (v*dt*cos(theta_new))/omega - (v*(sin(theta_new) - sin(theta)))/(omega^2);
            F(2,3) = (-cos(theta_new) + cos(theta)) / omega;
            F(2,4) = (v/omega) * (sin(theta_new) - sin(theta));
            F(2,5) = (v*dt*sin(theta_new))/omega - (v*(-cos(theta_new) + cos(theta)))/(omega^2);
            F(4,5) = dt; 
        else
            x_pred = pos_x + v*cos(theta)*dt;
            y_pred = pos_y + v*sin(theta)*dt;
            
            F(1,3) = cos(theta)*dt;
            F(1,4) = -v*sin(theta)*dt;
            F(1,5) = -0.5 * v * dt^2 * sin(theta);
            F(2,3) = sin(theta)*dt;
            F(2,4) = v*cos(theta)*dt;
            F(2,5) = 0.5 * v * dt^2 * cos(theta);  
            F(4,5) = dt; 
        end
        
        state_pred = [x_pred; y_pred; v; theta_new; omega];
        
        P_pred = F * P * F' + Q;
        z = y - H * state_pred;
        S = H * P_pred * H' + R;
        K = P_pred * H' / S;
        
        x_state = state_pred + K * z;
        P = (eye(5) - K * H) * P_pred;
        
        x_history(:,k) = x_state;
    end
    
    % Store the results of this iteration
    err_all(iter, :) = sqrt((data_true.x - x_history(1,:)).^2 + (data_true.y - x_history(2,:)).^2);
    x_est_all(iter, :) = x_history(1,:);
    y_est_all(iter, :) = x_history(2,:);
    v_est_all(iter, :) = x_history(3,:);
    omega_est_all(iter, :) = rad2deg(x_history(5,:));
end
disp('Simulation Complete. Generating statistical plots...');

%% 3. STATISTICAL AGGREGATION
err_rms = sqrt(mean(err_all.^2, 1));
err_std = std(err_all, 0, 1);

v_mean = mean(v_est_all, 1);
v_std = std(v_est_all, 0, 1);

omega_mean = mean(omega_est_all, 1);
omega_std = std(omega_est_all, 0, 1);

t_fill = [data_true.t, fliplr(data_true.t)];

%% 4. VISUALIZATION
figure('Name', 'CTRV Monte Carlo: Tracking & Error', 'Position', [100, 100, 1200, 500]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 2); hold on;
for iter = 1:num_seeds
    plot(x_est_all(iter,:), y_est_all(iter,:), 'b-', 'LineWidth', 0.5, 'Color', [0 0 1 0.3]);
end
legend('True Flight Path', 'CTRV Iterations');
title('Overlay of 10 Monte Carlo Tracks'); axis equal; grid on;

subplot(1,2,2);
fill(t_fill, [err_rms + err_std, fliplr(max(0, err_rms - err_std))], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, err_rms, 'b-', 'LineWidth', 2);
legend('\pm 1 Std Dev', 'RMS Error');
title('CTRV Statistical Tracking Error'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;

figure('Name', 'CTRV Monte Carlo: Physics Diagnostics', 'Position', [150, 150, 1200, 500]);
subplot(2,1,1);
fill(t_fill, [v_mean + v_std, fliplr(v_mean - v_std)], 'm', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, v_mean, 'm-', 'LineWidth', 2);
hold on;
plot(data_true.t, v_true, 'k-', 'LineWidth', 2);
title('Estimated Linear Velocity (v)'); xlabel('Time (s)'); ylabel('m/s'); grid on;

subplot(2,1,2);
fill(t_fill, [omega_mean + omega_std, fliplr(omega_mean - omega_std)], 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, omega_mean, 'g-', 'LineWidth', 2);
title('Estimated Turn Rate (\omega)'); xlabel('Time (s)'); ylabel('deg/s'); grid on;
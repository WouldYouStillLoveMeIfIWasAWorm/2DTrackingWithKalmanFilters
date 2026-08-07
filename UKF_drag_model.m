clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-2;  
q_pos = 0.2; 
q_vel = 0.3;
q_theta = 0.02;  
q_mat = diag([q_pos,q_pos, q_vel, q_theta]);

% Aerodynamic Constants (SU-35 Profile Approximation)
k_p = 2e-5;    % Parasitic Drag Coefficient
k_i = 2e-3;    % Induced Drag (Energy Bleed) Coefficient

%% 1. RK4 Aerodynamic Physics Engine
% State: [x; y; v; theta; omega; Thrust; alpha]
% dv/dt = Thrust - Parasitic Drag - Induced Drag (Energy Bleed)
calc_dX = @(X) [X(3)*cos(X(4));  
                X(3)*sin(X(4));  
                X(6) - k_p*X(3)^2 - k_i*(X(5)^2)*(X(3)^2); 
                X(5);            
                X(7);            
                0;               % dThrust/dt = 0 (Assume piecewise constant pilot throttle)
                0];              % dalpha/dt = 0 (Assume piecewise constant pilot stick input)

%% 2. 60-Second SU-35 Dogfight Simulator (Extreme Maneuvering)
t_sim = 0:dt:60; 
len = length(t_sim);
data_true.t = t_sim; 
data_true.x = zeros(1, len); data_true.y = zeros(1, len);
data_true.vel = zeros(1, len); data_true.theta = zeros(1, len); 
data_true.omega = zeros(1, len); data_true.thrust = zeros(1, len);
data_true.alpha = zeros(1, len); data_true.accel = zeros(1, len); % Derived for plotting
% Initial State: Flying at 200 m/s at heading 45deg with normalised thrust 20m/s^2
X_true = [0; 0; 200; pi/4; 0; 20; 0];
for i = 1:len
    t = t_sim(i);
    
    % --- Pilot Command Profile ---
    if t <= 15
        T_cmd = 15; alpha_cmd = 0; % Full Afterburner, straight line
    elseif t > 15 && t <= 20
        T_cmd = 10; alpha_cmd = deg2rad(15); % Sustained High-G Turn (Energy Bleed!)
    elseif t > 20 && t <= 25
        T_cmd = 0; alpha_cmd = deg2rad(-25); % Throttle Cut, Violent reversal (Snap Roll)
    elseif t > 25 && t <= 35
        T_cmd = 15; alpha_cmd = deg2rad(5*sin(2*pi*(t-25)/5)); % Evasive S-Turns
    elseif t > 35 && t <= 40
        T_cmd = 0; % cut throttle again
    elseif t > 40 && t <= 50
        T_cmd = 15; alpha_cmd = deg2rad(10); % speeding away in a curve
    elseif t > 50 && t <= 55
        T_cmd = 15; alpha_cmd = deg2rad(-10); % opposite curve
    else 
        T_cmd = 25; alpha_cmd = 0; 
    end
    
    % Convert pilot commands to reality with the necessary physical
    % considerations like time that physical wings and engines need to go
    % to full value
    tau_engine = 1.5; % one and half seconds time constant for engine
    tau_stick = 0.7;  % 0.7 second time constant for turning 
    
    X_true(6) = X_true(6) + (T_cmd - X_true(6)) * (1 - exp(-dt/tau_engine));
    X_true(7) = X_true(7) + (alpha_cmd - X_true(7)) * (1 - exp(-dt/tau_stick));
    
    % Store current state
    data_true.x(i) = X_true(1); data_true.y(i) = X_true(2);
    data_true.vel(i) = X_true(3); data_true.theta(i) = X_true(4);
    data_true.omega(i) = X_true(5); data_true.thrust(i) = X_true(6);
    data_true.alpha(i) = X_true(7);
    data_true.accel(i) = X_true(6) - k_p*X_true(3)^2 - k_i*(X_true(5)^2)*(X_true(3)^2);
    
    % RK4 Step
    if i < len
        k1 = calc_dX(X_true);
        k2 = calc_dX(X_true + 0.5*dt*k1);
        k3 = calc_dX(X_true + 0.5*dt*k2);
        k4 = calc_dX(X_true + dt*k3);
        X_true = X_true + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
    end
end

%% 3. MONTE CARLO SETUP

seed_list = [4, 9, 15, 17, 33, 47, 69, 74, 94, 96, 103, 225, 404, 500, 6969, 8008];
num_seeds = length(seed_list);
err_all = zeros(num_seeds, len);
x_est_all = zeros(num_seeds, len); y_est_all = zeros(num_seeds, len);
v_est_all = zeros(num_seeds, len); theta_est_all = zeros(num_seeds, len);
omega_est_all = zeros(num_seeds, len); thrust_est_all = zeros(num_seeds, len);
alpha_est_all = zeros(num_seeds, len); accel_est_all = zeros(num_seeds, len);
disp('Starting 7-State Aerodynamic RK4 UKF Monte Carlo Simulation...');

% Q Tune: The filter is heavily restricted on kinematics, forcing it to track 
% the pilot's Thrust and Stick inputs to explain the measurements.
Q = diag([1e-3, 1e-3, 4e-3, 1e-4, 4e-4, 0.4, 0.1]);

R = q_mat^2 * eye(4);
L = 7; 

alpha = 0.2; kappa = 0; beta = 2; 
lambda = alpha^2 * (L + kappa) - L;

Wm = [lambda/(L+lambda), repmat(1/(2*(L+lambda)), 1, 2*L)];
Wc = Wm + [(1 - alpha^2 + beta), zeros(1, 2*L)];
Wc_diag = diag(Wc); 
    

for iter = 1:num_seeds
    
    fprintf('Running seed %d of %d...\n', iter, num_seeds);
    rng(seed_list(iter));
    
    % Radar sees X, Y, V, Theta
    measurements = [data_true.x; data_true.y; data_true.vel; data_true.theta] + q_mat*randn(4, len); 
    
    % UKF State: [x, y, v, theta, omega, Thrust, alpha]
    state = [measurements(1,1); measurements(2,1); measurements(3,1); measurements(4,1); 0; 20; 0];  
    
    P = diag([1, 1, 3, 0.1, 0.3, 2, 1]);
    state_history = [state, zeros(L, len-1)];
    
    %% 4. THE UKF LOOP
    for k = 2:len
        y = measurements(:,k);
        
        P_sqrt = chol((L + lambda) * P, 'lower'); 
        state_sig = [state, state + P_sqrt, state - P_sqrt];
        
        % NON-LINEAR AERODYNAMIC PREDICTION (RK4)
        state_sig_pred = zeros(L, 2*L + 1);
        for i = 1:(2*L + 1)
            X_i = state_sig(:,i);
            
            k1 = calc_dX(X_i);
            k2 = calc_dX(X_i + 0.5*dt*k1);
            k3 = calc_dX(X_i + 0.5*dt*k2);
            k4 = calc_dX(X_i + dt*k3);
            
            state_sig_pred(:,i) = X_i + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
        end
        
        x_pred = sum(Wm .* state_sig_pred, 2);
        X_diff = state_sig_pred - x_pred; 
        X_diff(4,:) = atan2(sin(X_diff(4,:)), cos(X_diff(4,:))); 
        
        Z_sig = state_sig_pred(1:4, :);
        z_pred = sum(Wm .* Z_sig, 2);
        Z_diff = Z_sig - z_pred;
        
        P_pred = Q + X_diff * Wc_diag * X_diff';
        S = R + Z_diff * Wc_diag * Z_diff';
        T = X_diff * Wc_diag * Z_diff';
        
        K = T / S;
        z_diff = y - z_pred;
        z_diff(4) = atan2(sin(z_diff(4)), cos(z_diff(4)));
        
        state = x_pred + K * z_diff;
        P = P_pred - K * S * K';

        accel_est_all(iter, k) = (state(3) - state_history(3,k-1)) / dt;
        state_history(:,k) = state;
    end
    
    err_all(iter, :) = sqrt((data_true.x - state_history(1,:)).^2 + (data_true.y - state_history(2,:)).^2);
    x_est_all(iter, :) = state_history(1, :);
    y_est_all(iter, :) = state_history(2, :);
    v_est_all(iter, :) = state_history(3,:);
    theta_est_all(iter, :) = rad2deg(state_history(4,:));
    omega_est_all(iter, :) = rad2deg(state_history(5,:));
    thrust_est_all(iter, :) = state_history(6,:);
    alpha_est_all(iter, :) = rad2deg(state_history(7,:));
    
    % Derive the UKF's internal belief of total Acceleration
    % accel_est_all(iter, :) = state_history(6,:) - k_p.*(state_history(3,:).^2 + Q(3)^2) - k_i.*(state_history(5,:).^2 + Q(5)^2).*(state_history(3,:).^2 + Q(3)^2);
end

disp('Simulation Complete. Generating statistical plots...');

%% 5. STATISTICAL AGGREGATION
err_rms = sqrt(mean(err_all.^2, 1)); err_std = std(err_all, 0, 1);
v_mean = mean(v_est_all, 1); v_std = std(v_est_all, 0, 1);
theta_mean = mean(theta_est_all, 1); theta_std = std(theta_est_all, 0, 1);
omega_mean = mean(omega_est_all, 1); omega_std = std(omega_est_all, 0, 1);
thrust_mean = mean(thrust_est_all, 1); thrust_std = std(thrust_est_all, 0, 1);
alpha_mean = mean(alpha_est_all, 1); alpha_std = std(alpha_est_all, 0, 1);
accel_mean = mean(accel_est_all, 1); accel_std = std(accel_est_all, 0, 1);
t_fill = [data_true.t, fliplr(data_true.t)];
%% 6. VISUALIZATION
% ERROR 
figure('Name', 'Aerodynamic Model Error', 'Position', [100, 100, 1200, 450]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 2); hold on;
for iter = 1:num_seeds
    plot(x_est_all(iter,:), y_est_all(iter,:), 'b-', 'LineWidth', 0.5, 'Color', [0 0 1 0.3]);
end
legend('True Flight Path', 'Iterations');
title('Overlay of 16 Tracks'); axis equal; grid on;
subplot(1,2,2);
fill(t_fill, [err_rms + err_std, fliplr(max(0, err_rms - err_std))], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, err_rms, 'b-', 'LineWidth', 2);
legend('\pm 1 Std Dev', 'RMS Error');
title('Statistical Tracking Error Profile'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;
% Detailed statistics 
figure('Name', 'Aerodynamic Model Complete  Diagnostics', 'Position', [100, 100, 1600, 900]);
% Velocity (Watch the Energy Bleed!)
subplot(3,2,1);
fill(t_fill, [v_mean + v_std, fliplr(max(0, v_mean - v_std))], 'c', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, v_mean, 'c-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.vel, 'k-', 'LineWidth', 2);
title('Velocity (v) - Observe the Induced Drag Speed Bleed'); xlabel('Time (s)'); ylabel('m/s'); grid on;
% Specific Thrust (Pilot Throttle Input)
subplot(3,2,2);
fill(t_fill, [thrust_mean + thrust_std, fliplr(thrust_mean - thrust_std)], 'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, thrust_mean, 'r-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.thrust, 'k-', 'LineWidth', 2);
title('Estimated Pilot Thrust Command'); xlabel('Time (s)'); ylabel('Specific Thrust'); grid on;
% Net Acceleration (Derived from Aero Model)
subplot(3,2,3);
fill(t_fill, [accel_mean + accel_std, fliplr(accel_mean - accel_std)], 'm', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, accel_mean, 'm-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.accel, 'k-', 'LineWidth', 2);
title('Total Airframe Acceleration'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;
% Heading (Yaw)
subplot(3,2,4);
fill(t_fill, [theta_mean + theta_std, fliplr(theta_mean - theta_std)], 'y', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, theta_mean, 'y-', 'LineWidth', 2); hold on; plot(data_true.t, rad2deg(data_true.theta), 'k-', 'LineWidth', 2);
title('Heading (\theta)'); xlabel('Time (s)'); ylabel('deg'); grid on;
% Turn Rate
subplot(3,2,5);
fill(t_fill, [omega_mean + omega_std, fliplr(omega_mean - omega_std)], 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, omega_mean, 'g-', 'LineWidth', 2); hold on; plot(data_true.t, rad2deg(data_true.omega), 'k-', 'LineWidth', 2);
title('Turn Rate (\omega)'); xlabel('Time (s)'); ylabel('deg/s'); grid on;
% Turn Acceleration (Pilot Stick Input)
subplot(3,2,6);
fill(t_fill, [alpha_mean + alpha_std, fliplr(alpha_mean - alpha_std)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, alpha_mean, 'b-', 'LineWidth', 2); hold on; plot(data_true.t, rad2deg(data_true.alpha), 'k-', 'LineWidth', 2);
title('Turn Accel (\alpha) - Pilot Stick Input'); xlabel('Time (s)'); ylabel('deg/s^2'); grid on;


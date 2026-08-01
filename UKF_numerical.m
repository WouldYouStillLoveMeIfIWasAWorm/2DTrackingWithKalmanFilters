clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-2;
q_meas = 1.0; 

%% 1. RK4 Physics Engine Definition
% This anonymous function maps the State [x; y; v; theta; omega; a; j; alpha]
% to its exact derivative [dx; dy; dv; dtheta; domega; da; dj; dalpha]
calc_dX = @(X) [X(3)*cos(X(4));  % dx/dt = v * cos(theta)
                X(3)*sin(X(4));  % dy/dt = v * sin(theta)
                X(6);            % dv/dt = a
                X(5);            % dtheta/dt = omega
                X(8);            % domega/dt = alpha
                X(7);            % da/dt = j
                0;               % dj/dt = 0 (Constant Jerk assumption)
                0];              % dalpha/dt = 0 (Constant Turn Accel assumption)

%% 2. 60-Second A2A Missile Simulator (RK4 Integrated)
t_sim = 0:dt:60; 
len = length(t_sim);

% Pre-allocate true state storage
data_true.t = t_sim; 
data_true.x = zeros(1, len); data_true.y = zeros(1, len);
data_true.vel = zeros(1, len); data_true.theta = zeros(1, len); 
data_true.omega = zeros(1, len); data_true.accel = zeros(1, len);
data_true.j = zeros(1, len); data_true.alpha = zeros(1, len);

% Initial State: [x=0, y=0, v=0, theta=pi/4, omega=0, a=0, j=0, alpha=0]
X_true = [0; 0; 0; pi/4; 0; 0; 0; 0];

for i = 1:len
    t = t_sim(i);
    
    % --- Command Profile ---
    if t <= 5 
        j_cmd = 10; alpha_cmd = 0;
    elseif t > 5 && t <= 10
        j_cmd = 0; alpha_cmd = 0;
    elseif t > 10 && t <= 15
        j_cmd = -10; alpha_cmd = 0;
    elseif t > 15 && t <= 30
        j_cmd = 0; alpha_cmd = deg2rad(2);
    elseif t > 30 && t <= 45
        j_cmd = 0; alpha_cmd = -deg2rad(2);
    else
        j_cmd = 0; alpha_cmd = deg2rad(10*sin(2*pi*(t-30)/5)); 
    end
    
    % Inject commands into the state vector
    X_true(7) = j_cmd;
    X_true(8) = alpha_cmd;
    
    % Store current state
    data_true.x(i) = X_true(1); data_true.y(i) = X_true(2);
    data_true.vel(i) = X_true(3); data_true.theta(i) = X_true(4);
    data_true.omega(i) = X_true(5); data_true.accel(i) = X_true(6);
    data_true.j(i) = X_true(7); data_true.alpha(i) = X_true(8);
    
    % --- RK4 Integration Step ---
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
vel_est_all = zeros(num_seeds, len); theta_est_all = zeros(num_seeds, len);
omega_est_all = zeros(num_seeds, len); accel_est_all = zeros(num_seeds, len);
j_est_all = zeros(num_seeds, len); alpha_est_all = zeros(num_seeds, len);

disp('Starting 8-State RK4 UKF Monte Carlo Simulation...');

for iter = 1:num_seeds
    fprintf('Running seed %d of %d...\n', iter, num_seeds);
    rng(seed_list(iter));
    measurements = [data_true.x; data_true.y; data_true.vel; data_true.theta] + q_meas*randn(4, len); 
    
    % State is [x, y, vel, theta, omega, accel, j, alpha]
    state = [measurements(1,1); measurements(2,1); measurements(3,1); pi/4; measurements(4,1); 0; 0; 0];  
    
    % FIXED P: P(4,4) set to 0.1 to avoid the Cosine Peak Bias!
    P = diag([5, 5, 10, 0.1, 10, 20, 40, 40]); 
    
    % FIXED Q (The Master Tune): Strangle lower derivatives, massive allowance on Jerk/Alpha
    Q = diag([1e-4, 1e-4, 1e-3, 1e-4, 1e-3, 0.1, 50.0, 50.0]); 
    
    R = q_meas^2 * eye(4);
    
    % --- UKF INITIALIZATION ---
    L = size(state, 1); 
    alpha = 0.2; kappa = 0; beta = 2; 
    lambda = alpha^2 * (L + kappa) - L;
    
    Wm = [lambda/(L+lambda), repmat(1/(2*(L+lambda)), 1, 2*L)];
    Wc = Wm + [(1 - alpha^2 + beta), zeros(1, 2*L)];
    Wc_diag = diag(Wc); 
    
    state_history = zeros(L, len);
    
    %% 4. THE UKF LOOP
    for k = 2:len
        y = measurements(:,k);
        
        % 1. GENERATE SIGMA POINTS 
        P_sqrt = chol((L + lambda) * P, 'lower'); 
        state_sig = [state, state + P_sqrt, state - P_sqrt];
        
        % 2. NON-LINEAR PREDICTION (Vectorized RK4)
        state_sig_pred = zeros(L, 2*L + 1);
        for i = 1:(2*L + 1)
            X_i = state_sig(:,i);
            
            % 4th-Order Runge-Kutta Step!
            k1 = calc_dX(X_i);
            k2 = calc_dX(X_i + 0.5*dt*k1);
            k3 = calc_dX(X_i + 0.5*dt*k2);
            k4 = calc_dX(X_i + dt*k3);
            
            state_sig_pred(:,i) = X_i + (dt/6)*(k1 + 2*k2 + 2*k3 + k4);
        end
        
        % Mean Recombination
        x_pred = sum(Wm .* state_sig_pred, 2);
        X_diff = state_sig_pred - x_pred; 
        X_diff(4,:) = atan2(sin(X_diff(4,:)), cos(X_diff(4,:))); 
        
        % 3. MEASUREMENT PROJECTION
        Z_sig = state_sig_pred([1:4], :);
        z_pred = sum(Wm .* Z_sig, 2);
        Z_diff = Z_sig - z_pred;
        
        % 4. COVARIANCE CALCULATION 
        P_pred = Q + X_diff * Wc_diag * X_diff';
        S = R + Z_diff * Wc_diag * Z_diff';
        T = X_diff * Wc_diag * Z_diff';
        
        % 5. KALMAN UPDATE
        K = T / S;
        z_diff = y - z_pred;
        state = x_pred + K * z_diff;
        P = P_pred - K * S * K';
        
        state_history(:,k) = state;
    end
    
    % Store Monte Carlo results
    err_all(iter, :) = sqrt((data_true.x - state_history(1,:)).^2 + (data_true.y - state_history(2,:)).^2);
    x_est_all(iter, :) = state_history(1,:);
    y_est_all(iter, :) = state_history(2,:);
    vel_est_all(iter, :) = state_history(3,:);
    theta_est_all(iter, :) = rad2deg(state_history(4,:));
    omega_est_all(iter, :) = rad2deg(state_history(5,:));
    accel_est_all(iter, :) = state_history(6,:);
    j_est_all(iter, :) = state_history(7,:);
    alpha_est_all(iter, :) = rad2deg(state_history(8,:));
end
disp('Simulation Complete. Generating statistical plots...');

%% 5. STATISTICAL AGGREGATION
err_rms = sqrt(mean(err_all.^2, 1)); err_std = std(err_all, 0, 1);
a_mean = mean(accel_est_all, 1); a_std = std(accel_est_all, 0, 1);
v_mean = mean(vel_est_all, 1); v_std = std(vel_est_all, 0, 1);
theta_mean = mean(theta_est_all, 1); theta_std = std(theta_est_all, 0, 1);
omega_mean = mean(omega_est_all, 1); omega_std = std(omega_est_all, 0, 1);
j_mean = mean(j_est_all, 1); j_std = std(j_est_all, 0, 1);
alpha_mean = mean(alpha_est_all, 1); alpha_std = std(alpha_est_all, 0, 1);

t_fill = [data_true.t, fliplr(data_true.t)];

%% 6. VISUALIZATION

% ERROR 

figure('Name', 'UKF Monte Carlo: Tracking & Error', 'Position', [100, 100, 1200, 450]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 2); hold on;
for iter = 1:num_seeds
    plot(x_est_all(iter,:), y_est_all(iter,:), 'b-', 'LineWidth', 0.5, 'Color', [0 0 1 0.3]);
end
legend('True Flight Path', 'UKF Iterations');
title('Overlay of 16 Monte Carlo Tracks'); axis equal; grid on;
subplot(1,2,2);
fill(t_fill, [err_rms + err_std, fliplr(max(0, err_rms - err_std))], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, err_rms, 'b-', 'LineWidth', 2);
legend('\pm 1 Std Dev', 'RMS Error');
title('Statistical Tracking Error Profile'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;

% FULL DIAGNOSTICS 

figure('Name', '8-State UKF: Complete Physics Diagnostics', 'Position', [100, 100, 1400, 900]);

% Velocity
subplot(3,2,1);
fill(t_fill, [v_mean + v_std, fliplr(max(0, v_mean - v_std))], 'c', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, v_mean, 'c-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.vel, 'k-', 'LineWidth', 2);
title('Velocity (v)'); xlabel('Time (s)'); ylabel('m/s'); grid on;

% Heading (Yaw)
subplot(3,2,2);
fill(t_fill, [theta_mean + theta_std, fliplr(theta_mean - theta_std)], 'y', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, theta_mean, 'y-', 'LineWidth', 2); hold on; plot(data_true.t, rad2deg(data_true.theta), 'k-', 'LineWidth', 2);
title('Heading (\theta)'); xlabel('Time (s)'); ylabel('deg'); grid on;

% Acceleration
subplot(3,2,3);
fill(t_fill, [a_mean + a_std, fliplr(a_mean - a_std)], 'm', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, a_mean, 'm-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.accel, 'k-', 'LineWidth', 2);
title(sprintf('Acceleration (a) [q_{meas} = %.3f m]', q_meas)); xlabel('Time (s)'); ylabel('m/s^2'); grid on;

% Turn Rate
subplot(3,2,4);
fill(t_fill, [omega_mean + omega_std, fliplr(omega_mean - omega_std)], 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, omega_mean, 'g-', 'LineWidth', 2); hold on; plot(data_true.t, rad2deg(data_true.omega), 'k-', 'LineWidth', 2);
title('Turn Rate (\omega)'); xlabel('Time (s)'); ylabel('deg/s'); grid on;

% Jerk
subplot(3,2,5);
fill(t_fill, [j_mean + j_std, fliplr(j_mean - j_std)], 'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, j_mean, 'r-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.j, 'k-', 'LineWidth', 2);
title('Linear Jerk (j)'); xlabel('Time (s)'); ylabel('m/s^3'); grid on;

% Turn Acceleration
subplot(3,2,6);
fill(t_fill, [alpha_mean + alpha_std, fliplr(alpha_mean - alpha_std)], 'b', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, alpha_mean, 'b-', 'LineWidth', 2); hold on; plot(data_true.t, rad2deg(data_true.alpha), 'k-', 'LineWidth', 2);
title('Turn Accel (\alpha)'); xlabel('Time (s)'); ylabel('deg/s^2'); grid on;
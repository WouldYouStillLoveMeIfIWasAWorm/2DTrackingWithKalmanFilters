clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-2;  
q_pos = 0.1; 
q_vel = 0.2;
q_theta = 0.01;  
q_mat = diag([q_pos,q_pos, q_vel, q_theta]);

% Aerodynamic Constants (SU-35 Profile Approximation)
k_p = 2e-5;    
k_i = 2e-3;    

%% 1. RK4 Aerodynamic Physics Engine (TRUE SIMULATOR ONLY)
calc_dX_true = @(X) [X(3)*cos(X(4));  
                     X(3)*sin(X(4));  
                     X(6) - k_p*X(3)*abs(X(3)) - k_i*(X(5)^2)*(X(3)*abs(X(3))); 
                     X(5);            
                     X(7);            
                     0;               
                     0];              

%% 2. 60-Second SU-35 Dogfight Simulator
t_sim = 0:dt:60; 
len = length(t_sim);

data_true.t = t_sim; 
data_true.x = zeros(1, len); data_true.y = zeros(1, len);
data_true.vel = zeros(1, len); data_true.theta = zeros(1, len); 
data_true.omega = zeros(1, len); data_true.accel = zeros(1, len);

% True State: [x; y; v; theta; omega; Thrust; alpha]
X_true = [0; 0; 200; pi/4; 0; 20; 0];

for i = 1:len
    t = t_sim(i);
    
    % --- Pilot Command Profile ---
    if t <= 15
        T_cmd = 15; alpha_cmd = 0;
    elseif t > 15 && t <= 20
        T_cmd = 10; alpha_cmd = deg2rad(15);
    elseif t > 20 && t <= 25
        T_cmd = 0; alpha_cmd = deg2rad(-25);
    elseif t > 25 && t <= 35
        T_cmd = 15; alpha_cmd = deg2rad(5*sin(2*pi*(t-25)/5));
    elseif t > 35 && t <= 40
        T_cmd = 0;
    elseif t > 40 && t <= 50
        T_cmd = 15; alpha_cmd = deg2rad(10);
    elseif t > 50 && t <= 55
        T_cmd = 15; alpha_cmd = deg2rad(-10);
    else 
        T_cmd = 25; alpha_cmd = 0; 
    end
    
    % PT1 Smoothing Filters
    tau_engine = 1.5; 
    tau_stick = 0.7;  
    
    X_true(6) = X_true(6) + (T_cmd - X_true(6)) * (1 - exp(-dt/tau_engine));
    X_true(7) = X_true(7) + (alpha_cmd - X_true(7)) * (1 - exp(-dt/tau_stick));
    
    data_true.x(i) = X_true(1); data_true.y(i) = X_true(2);
    data_true.vel(i) = X_true(3); data_true.theta(i) = X_true(4);
    data_true.omega(i) = X_true(5); 
    
    % True Acceleration (Derived)
    data_true.accel(i) = X_true(6) - k_p*X_true(3)^2 - k_i*(X_true(5)^2)*(X_true(3)^2);
    data_true.thrust(i) = X_true(6);
    
    if i < len
        k1 = calc_dX_true(X_true);
        k2 = calc_dX_true(X_true + 0.5*dt*k1);
        k3 = calc_dX_true(X_true + 0.5*dt*k2);
        k4 = calc_dX_true(X_true + dt*k3);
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
j_est_all = zeros(num_seeds, len); 

disp('Starting 7-State ANALYTICAL UKF on Aerodynamic Target...');

for iter = 1:num_seeds
    fprintf('Running seed %d of %d...\n', iter, num_seeds);
    rng(seed_list(iter));
    
    measurements = [data_true.x; data_true.y; data_true.vel; data_true.theta] + q_mat*randn(4, len); 
    
    % UKF State Vector: [x, y, v, theta, omega, a, j] (7 STATES)
    state = [measurements(1,1); measurements(2,1); measurements(3,1); measurements(4,1); 0; 0; 0];  
    
    P = diag([0.2, 0.2, 1, 0.1, 0.5, 5, 25]);
    
    % Q Tune: Locked kinematics, massive sponge on Jerk
    Q = diag([2e-4, 2e-4, 1e-3, 1e-4, 5e-4, 1.0, 5.0]);
    R = q_mat^2 * eye(4);
    
    L = 7; 
    alpha = 0.2; kappa = 0; beta = 2; 
    lambda = alpha^2 * (L + kappa) - L;
    
    Wm = [lambda/(L+lambda), repmat(1/(2*(L+lambda)), 1, 2*L)];
    Wc = Wm + [(1 - alpha^2 + beta), zeros(1, 2*L)];
    Wc_diag = diag(Wc); 
    
    state_history = [state, zeros(L, len-1)];
    
    %% 4. THE UKF LOOP
    for k = 2:len
        y = measurements(:,k);
        
        P_sqrt = chol((L + lambda) * P, 'lower'); 
        state_sig = [state, state + P_sqrt, state - P_sqrt];
        
        % 2. NON-LINEAR PREDICTION (Pure Analytical Integration by Parts)
        state_sig_pred = zeros(L, 2*L + 1);
        for i = 1:(2*L + 1)
            p_x = state_sig(1,i);     p_y = state_sig(2,i);         
            p_v = state_sig(3,i);     p_theta = state_sig(4,i);           
            p_omega = state_sig(5,i); p_a = state_sig(6,i);
            p_j = state_sig(7,i);
            
            if abs(p_omega) > 1e-4       
                dx_v = (p_v/p_omega) * (sin(p_theta + p_omega*dt) - sin(p_theta));
                dy_v = (p_v/p_omega) * (-cos(p_theta + p_omega*dt) + cos(p_theta));
                
                dx_a = (p_a/p_omega)*dt*sin(p_theta + p_omega*dt) + (p_a/(p_omega^2))*(cos(p_theta + p_omega*dt) - cos(p_theta));
                dy_a = -(p_a/p_omega)*dt*cos(p_theta + p_omega*dt) + (p_a/(p_omega^2))*(sin(p_theta + p_omega*dt) - sin(p_theta));
                
                dx_j = 0.5*p_j * ( (dt^2/p_omega)*sin(p_theta + p_omega*dt) + (2*dt/(p_omega^2))*cos(p_theta + p_omega*dt) - (2/(p_omega^3))*(sin(p_theta + p_omega*dt) - sin(p_theta)) );
                dy_j = 0.5*p_j * ( -(dt^2/p_omega)*cos(p_theta + p_omega*dt) + (2*dt/(p_omega^2))*sin(p_theta + p_omega*dt) + (2/(p_omega^3))*(cos(p_theta + p_omega*dt) - cos(p_theta)) );
                
                p_x = p_x + dx_v + dx_a + dx_j;
                p_y = p_y + dy_v + dy_a + dy_j;
            else
                p_x = p_x + p_v*dt*cos(p_theta) + 0.5*p_a*dt^2*cos(p_theta) + (1/6)*p_j*dt^3*cos(p_theta);           
                p_y = p_y + p_v*dt*sin(p_theta) + 0.5*p_a*dt^2*sin(p_theta) + (1/6)*p_j*dt^3*sin(p_theta);           
            end
            
            p_v = p_v + p_a*dt + 0.5*p_j*dt^2; 
            p_a = p_a + p_j*dt;
            p_theta = p_theta + p_omega*dt;
                 
            state_sig_pred(:,i) = [p_x; p_y; p_v; p_theta; p_omega; p_a; p_j];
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
        
        state_history(:,k) = state;
    end
    
    err_all(iter, :) = sqrt((data_true.x - state_history(1,:)).^2 + (data_true.y - state_history(2,:)).^2);
    x_est_all(iter, :) = state_history(1,:); 
    y_est_all(iter, :) = state_history(2,:);
    vel_est_all(iter, :) = state_history(3,:); 
    theta_est_all(iter, :) = rad2deg(state_history(4,:));
    omega_est_all(iter, :) = rad2deg(state_history(5,:)); 
    accel_est_all(iter, :) = state_history(6,:);
    j_est_all(iter, :) = state_history(7,:);
end
disp('Simulation Complete. Generating statistical plots...');

%% 5. STATISTICAL AGGREGATION
err_rms = sqrt(mean(err_all.^2, 1)); err_std = std(err_all, 0, 1);
a_mean = mean(accel_est_all, 1); a_std = std(accel_est_all, 0, 1);
thrust_est_mean = mean(accel_est_all + k_p*vel_est_all.^2 + k_i*(vel_est_all.^2).*(deg2rad(omega_est_all).^2), 1); 
thrust_est_std = std(accel_est_all + k_p*vel_est_all.^2 + k_i*(vel_est_all.^2).*(deg2rad(omega_est_all).^2), 0, 1);
v_mean = mean(vel_est_all, 1); v_std = std(vel_est_all, 0, 1);
theta_mean = mean(theta_est_all, 1); theta_std = std(theta_est_all, 0, 1);
omega_mean = mean(omega_est_all, 1); omega_std = std(omega_est_all, 0, 1);
j_mean = mean(j_est_all, 1); j_std = std(j_est_all, 0, 1);

t_fill = [data_true.t, fliplr(data_true.t)];

%% 6. VISUALIZATION
figure('Name', 'Analytical Filter Tracking Real Aerodynamics', 'Position', [100, 100, 1200, 450]);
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

figure('Name', 'Analytical UKF: Ignorant Physics Diagnostics', 'Position', [100, 100, 1400, 900]);

subplot(3,2,1:2);
fill(t_fill, [v_mean + v_std, fliplr(max(0, v_mean - v_std))], 'c', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, v_mean, 'c-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.vel, 'k-', 'LineWidth', 2);
title('Velocity (v) - Tracked perfectly without Drag Equations!'); xlabel('Time (s)'); ylabel('m/s'); grid on;

subplot(3,2,3);
fill(t_fill, [theta_mean + theta_std, fliplr(theta_mean - theta_std)], 'y', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, theta_mean, 'y-', 'LineWidth', 2); hold on; plot(data_true.t, rad2deg(data_true.theta), 'k-', 'LineWidth', 2);
title('Heading (\theta)'); xlabel('Time (s)'); ylabel('deg'); grid on;

subplot(3,2,4);
fill(t_fill, [a_mean + a_std, fliplr(a_mean - a_std)], 'm', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, a_mean, 'm-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.accel, 'k-', 'LineWidth', 2);
title('Net Acceleration (a) - Matches True Aero Net'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;

subplot(3,2,5);
fill(t_fill, [omega_mean + omega_std, fliplr(omega_mean - omega_std)], 'g', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, omega_mean, 'g-', 'LineWidth', 2); hold on; plot(data_true.t, rad2deg(data_true.omega), 'k-', 'LineWidth', 2);
title('Turn Rate (\omega)'); xlabel('Time (s)'); ylabel('deg/s'); grid on;

subplot(3,2,6);
fill(t_fill, [j_mean + j_std, fliplr(j_mean - j_std)], 'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, j_mean, 'r-', 'LineWidth', 2); hold on; 
title('Linear Jerk (j) - The Master Sponge'); xlabel('Time (s)'); ylabel('m/s^3'); grid on;

figure; 
fill(t_fill, [thrust_est_mean + thrust_est_std, fliplr(thrust_est_mean - thrust_est_std)], 'm', 'FaceAlpha', 0.2, 'EdgeColor', 'none'); hold on;
plot(data_true.t, thrust_est_mean, 'm-', 'LineWidth', 2); hold on; plot(data_true.t, data_true.thrust, 'k-', 'LineWidth', 2);
title('Normalised Thrust'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;
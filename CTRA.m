clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-2;
q_meas = 1.0; % High radar noise for a realistic missile track

%% 1. 60-Second A2A Missile Simulator
t_sim = 0:dt:60;
len = length(t_sim);
x_true = zeros(1, len);
y_true = zeros(1, len);
vx = 0; vy = 0; % Start at rest
theta = pi/4;   % Launch angle
v = 0; 
for i = 2:len
    t = t_sim(i);
    
    % Phase 1: 0-10s (Boost Phase - non-linear acceleration)
    if t <= 10
        omega = 0;
        v = v + (20 + 10*t)*dt; 
        
    % Phase 2: 10-20s (Coasting straight line)
    elseif t > 10 && t <= 20
        omega = 0;
        
    % Phase 3: 20-30s (Intercept Maneuver - turn keeps getting sharper)
    elseif t > 20 && t <= 30
        omega = deg2rad(10 + t);
        
    % Phase 4: 30-40s (Snap-back Evasion - opposite turn, gets sharper)
    elseif t > 30 && t <= 40
        omega = deg2rad(10 - t);
        
    % Phase 5: 40-60s (Terminal Weaving - Sine wave of turn rate one in four seconds)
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

%% Add radar noise, for loop
measurements = [data_true.x; data_true.y] + q_meas*randn(2, len); 

%% 2. CTRA EKF DEFINITIONS
% State Vector: [x, y, v, theta, omega, a]'
x_ekf = [measurements(1,1); measurements(2,1); 50; pi/4; 0; 0];  
P_ekf = diag([5, 5, 25, 5, 25, 100]); 

% Process Noise (Targeted heavily at the highest derivatives)
Q_ekf = diag([0.2, 0.2, 1.0, 0.2, 1.0, 5.0]); 

H_ekf = [1 0 0 0 0 0; 
         0 1 0 0 0 0]; % We only measure X and Y
         
R_ekf = q_meas^2 * eye(2);

x_est_ekf = zeros(6, len);

%% 3. THE CTRA EKF LOOP
for k = 2:len
    y = measurements(:,k);
    
    % Extract current states for readability
    pos_x = x_ekf(1); pos_y = x_ekf(2); 
    v_k = x_ekf(3); theta_k = x_ekf(4); 
    omega = x_ekf(5); a = x_ekf(6);
    
    theta_new = theta_k + omega*dt;
    
    % =======================================================
    % 1. The Non-Linear State Prediction & Calculus Nightmare
    % =======================================================
    F = eye(6);
    
    if abs(omega) > 1e-4
        % --- CTRA Non-Linear Prediction ---
        x_pred = pos_x + ((v_k + a*dt)/omega)*sin(theta_new) - (v_k/omega)*sin(theta_k) + (a/(omega^2))*(cos(theta_new) - cos(theta_k));
        y_pred = pos_y - ((v_k + a*dt)/omega)*cos(theta_new) + (v_k/omega)*cos(theta_k) + (a/(omega^2))*(sin(theta_new) - sin(theta_k));
        
        % --- The Massive CTRA Jacobian Matrix (F) ---
        
        % dx/dv
        F(1,3) = (sin(theta_new) - sin(theta_k)) / omega;
        % dx/dtheta
        F(1,4) = ((v_k + a*dt)/omega)*cos(theta_new) - (v_k/omega)*cos(theta_k) - (a/(omega^2))*(sin(theta_new) - sin(theta_k));
        % dx/domega
        df1_dw = (omega*dt*cos(theta_new) - (sin(theta_new) - sin(theta_k))) / (omega^2);
        df2_dw = (dt^2*cos(theta_new))/omega - (2*dt*sin(theta_new))/(omega^2) - (2*(cos(theta_new) - cos(theta_k)))/(omega^3);
        F(1,5) = v_k * df1_dw + a * df2_dw;
        % dx/da
        F(1,6) = (dt*sin(theta_new))/omega + (cos(theta_new) - cos(theta_k))/(omega^2);

        % dy/dv
        F(2,3) = -(cos(theta_new) - cos(theta_k)) / omega;
        % dy/dtheta
        F(2,4) = ((v_k + a*dt)/omega)*sin(theta_new) - (v_k/omega)*sin(theta_k) + (a/(omega^2))*(cos(theta_new) - cos(theta_k));
        % dy/domega
        dg1_dw = (omega*dt*sin(theta_new) + (cos(theta_new) - cos(theta_k))) / (omega^2);
        dg2_dw = (dt^2*sin(theta_new))/omega + (2*dt*cos(theta_new))/(omega^2) - (2*(sin(theta_new) - sin(theta_k)))/(omega^3);
        F(2,5) = v_k * dg1_dw + a * dg2_dw;
        % dy/da
        F(2,6) = -(dt*cos(theta_new))/omega + (sin(theta_new) - sin(theta_k))/(omega^2);
        
        % dv/da and dtheta/domega
        F(3,6) = dt;
        F(4,5) = dt;
        
    else
        % Fallback for straight line (omega near zero)
        x_pred = pos_x + v_k*dt*cos(theta_k) + 0.5*a*dt^2*cos(theta_k);
        y_pred = pos_y + v_k*dt*sin(theta_k) + 0.5*a*dt^2*sin(theta_k);
        
        F(1,3) = dt*cos(theta_k);
        F(1,4) = -(v_k*dt + 0.5*a*dt^2)*sin(theta_k);
        F(1,5) = -0.5 * v_k * dt^2 * sin(theta_k); % L'Hopital limit for dx/dw
        F(1,6) = 0.5*dt^2*cos(theta_k);
        
        F(2,3) = dt*sin(theta_k);
        F(2,4) = (v_k*dt + 0.5*a*dt^2)*cos(theta_k);
        F(2,5) = 0.5 * v_k * dt^2 * cos(theta_k);  % L'Hopital limit for dy/dw
        F(2,6) = 0.5*dt^2*sin(theta_k);
        
        F(3,6) = dt;
        F(4,5) = dt;
    end
    
    % Final predicted state
    x_ekf_pred = [x_pred; y_pred; v_k + a*dt; theta_new; omega; a];
    
    % =======================================================
    % 2. Standard Update Math
    % =======================================================
    P_ekf_pred = F * P_ekf * F' + Q_ekf;
    
    z_ekf = y - H_ekf * x_ekf_pred;
    S_ekf = H_ekf * P_ekf_pred * H_ekf' + R_ekf;
    K_ekf = P_ekf_pred * H_ekf' / S_ekf;
    
    x_ekf = x_ekf_pred + K_ekf * z_ekf;
    P_ekf = (eye(6) - K_ekf * H_ekf) * P_ekf_pred;
    
    x_est_ekf(:,k) = x_ekf;
end

%% 4. VISUALIZATION
% Calculate Tracking Error
err_ekf = sqrt((data_true.x - x_est_ekf(1,:)).^2 + (data_true.y - x_est_ekf(2,:)).^2);

figure('Name', 'The Standalone CTRA EKF', 'Position', [100, 100, 1200, 500]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 2); hold on;
plot(measurements(1,1:10:end), measurements(2,1:10:end), 'r.', 'MarkerSize', 4); 
plot(x_est_ekf(1,:), x_est_ekf(2,:), 'b-', 'LineWidth', 1.5);
legend('True Flight Path', 'Radar Blips', 'CTRA EKF Track');
title('60s Multi-Phase Missile Track'); axis equal; grid on;

subplot(1,2,2);
plot(data_true.t, err_ekf, 'b', 'LineWidth', 1.5);
title('Tracking Error Profile'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;

figure('Name', 'EKF Internal Physics Diagnostics', 'Position', [150, 150, 1200, 500]);
subplot(2,1,1);
plot(data_true.t, x_est_ekf(6,:), 'm', 'LineWidth', 1.5);
title('Estimated Linear Acceleration (a)'); xlabel('Time (s)'); ylabel('m/s^2'); grid on;

subplot(2,1,2);
plot(data_true.t, rad2deg(x_est_ekf(5,:)), 'g', 'LineWidth', 1.5);
title('Estimated Turn Rate (\omega)'); xlabel('Time (s)'); ylabel('deg/s'); grid on;


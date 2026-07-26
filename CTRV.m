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

% Add radar noise
measurements = [data_true.x; data_true.y] + q_meas*randn(2, len); 

%% 2. CTRV EKF DEFINITIONS 
% State: [x, y, v, theta, omega]'
x_ekf = [measurements(1,1); measurements(2,1); 50; pi/4; 0];  
P_ekf = diag([5, 5, 25, 5, 25]); 

% EKF Process Noise (Uncertainty in linear acc and turn acceleration)
Q_ekf = diag([0.2, 0.2, 1.0, 0.2, 1.0]);
H_ekf = [1 0 0 0 0; 0 1 0 0 0]; % We only measure X and Y
R_ekf = q_meas^2 * eye(2);

x_est_ekf = zeros(5, len);

%% 3. THE EKF LOOP
for k = 2:len
    y = measurements(:,k);
    
    % ==========================================
    %       THE EKF FILTER (CTRV Model)
    % ==========================================
    pos_x = x_ekf(1); pos_y = x_ekf(2); 
    vel = x_ekf(3); theta = x_ekf(4); omega = x_ekf(5);
    
    % 1. Non-Linear State Prediction
    if abs(omega) > 1e-4
        x_pred_ekf = pos_x + (vel/omega)*(sin(theta + omega*dt) - sin(theta));
        y_pred_ekf = pos_y + (vel/omega)*(-cos(theta + omega*dt) + cos(theta));
    else
        % Avoid division by zero if going straight
        x_pred_ekf = pos_x + vel*cos(theta)*dt;
        y_pred_ekf = pos_y + vel*sin(theta)*dt;
    end
    
    x_ekf_pred = [x_pred_ekf; y_pred_ekf; vel; theta + omega*dt; omega];
    
    % 2. The Jacobian (Calculus Derivative Matrix F)
    F = eye(5);
    if abs(omega) > 0.0001
        F(1,3) = (sin(theta + omega*dt) - sin(theta)) / omega;
        F(1,4) = (vel/omega) * (cos(theta + omega*dt) - cos(theta));
        F(1,5) = (vel*dt*cos(theta + omega*dt))/omega - (vel*(sin(theta + omega*dt) - sin(theta)))/(omega^2);
        
        F(2,3) = (-cos(theta + omega*dt) + cos(theta)) / omega;
        F(2,4) = (vel/omega) * (sin(theta + omega*dt) - sin(theta));
        F(2,5) = (vel*dt*sin(theta + omega*dt))/omega - (vel*(-cos(theta + omega*dt) + cos(theta)))/(omega^2);
    else
        % Linear fallback if turn rate is near zero
        x_pred_ekf = pos_x + vel*cos(theta)*dt;
        y_pred_ekf = pos_y + vel*sin(theta)*dt;
        
        F(1,3) = cos(theta)*dt;
        F(1,4) = -vel*sin(theta)*dt;
        F(1,5) = -0.5 * vel * dt^2 * sin(theta); % L'Hopital limit for dx/dw
        
        F(2,3) = sin(theta)*dt;
        F(2,4) = vel*cos(theta)*dt;
        F(2,5) = 0.5 * vel * dt^2 * cos(theta);  % L'Hopital limit for dy/dw
        
        F(4,5) = dt; 
    end
    
    % 3. Covariance Update (Using the Jacobian)
    P_ekf_pred = F * P_ekf * F' + Q_ekf;
    
    % 4. Standard Update
    z_ekf = y - H_ekf * x_ekf_pred;
    S_ekf = H_ekf * P_ekf_pred * H_ekf' + R_ekf;
    K_ekf = P_ekf_pred * H_ekf' / S_ekf;
    
    x_ekf = x_ekf_pred + K_ekf * z_ekf;
    P_ekf = (eye(5) - K_ekf * H_ekf) * P_ekf_pred;
    
    x_est_ekf(:,k) = x_ekf;
end

%% 4. VISUALIZATION ARENA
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
plot(data_true.t, x_est_ekf(3,:), 'm', 'LineWidth', 1.5);
title('Estimated Linear Velocity (v)'); xlabel('Time (s)'); ylabel('m/s'); grid on;

subplot(2,1,2);
plot(data_true.t, rad2deg(x_est_ekf(5,:)), 'g', 'LineWidth', 1.5);
title('Estimated Turn Rate (\omega)'); xlabel('Time (s)'); ylabel('deg/s'); grid on;
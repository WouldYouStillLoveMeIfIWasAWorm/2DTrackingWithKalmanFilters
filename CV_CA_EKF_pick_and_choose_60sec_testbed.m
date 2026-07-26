clc; 
clear; 
close all;

%% 0. Simulation Toggles
dt = 1e-2;
q_meas = 1.0; % High radar noise for a realistic missile track

% =========================================================================
% THE SWITCHBOARD: Turn models ON (1) or OFF (0) to test them!
% Array format: [Use_CV, Use_CA, Use_EKF]
active_models = [1, 1, 1]; 
% =========================================================================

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

%% 2. UNIFIED 7-STATE IMM DEFINITIONS [x, y, vx, vy, ax, ay, omega]
% Model 1: Constant Velocity (CV) - Kills ax, ay, omega
A1 = eye(7); A1(1,3) = dt; A1(2,4) = dt; 
A1(5,5) = 0; A1(6,6) = 0; A1(7,7) = 0; 
B1 = zeros(7,2); B1(1,1)=0.5*dt^2; B1(2,2)=0.5*dt^2; B1(3,1)=dt; B1(4,2)=dt;
Q1 = B1 * (1.0^2 * eye(2)) * B1';

% Model 2: Constant Acceleration (CA) - Kills omega
A2 = eye(7); A2(1,3) = dt; A2(2,4) = dt; A2(1,5) = 0.5*dt^2; A2(2,6) = 0.5*dt^2; A2(3,5) = dt; A2(4,6) = dt;
A2(7,7) = 0;
B2 = zeros(7,2); B2(1,1)=(1/6)*dt^3; B2(2,2)=(1/6)*dt^3; B2(3,1)=0.5*dt^2; B2(4,2)=0.5*dt^2; B2(5,1)=dt; B2(6,2)=dt;
Q2 = B2 * (5.0^2 * eye(2)) * B2';

% Model 3: EKF Process Noise
Q3 = diag([0.1, 0.1, 1.0, 1.0, 0, 0, 0.1]); 

% Measurement Setup
C = [1 0 0 0 0 0 0; 0 1 0 0 0 0 0];
R = q_meas^2 * eye(2); 

% Switchboard Probability Logic
TPM = [0.90 0.05 0.05; 0.05 0.90 0.05; 0.05 0.05 0.90]; 
cpm = active_models' / sum(active_models);
for i=1:3
    if ~active_models(i)
        TPM(:,i) = 0; TPM(i,:) = 0; TPM(i,i) = 1; 
    end
end
TPM = TPM ./ sum(TPM, 2); % Normalize valid rows

% Initial States
x1 = [measurements(1,1); measurements(2,1); 0; 0; 0; 0; 0];
x2 = x1; x3 = x1;
P1 = diag([10 10 100 100 1000 1000 100]);
P2 = P1; P3 = P1;

x_est = zeros(7, len);
prob_history = zeros(3, len);

%% 3. THE HYBRID IMM-EKF LOOP
for k = 2:len
    y = measurements(:,k);
    
    % --- MIXING ---
    fpm = TPM'*cpm; 
    M = zeros(3,3);
    for i=1:3
        for j=1:3
            if fpm(j) > 0, M(i,j) = TPM(i,j)*cpm(i)/fpm(j); else, M(i,j) = 0; end
        end
    end

    xm1 = M(1,1)*x1 + M(2,1)*x2 + M(3,1)*x3; 
    xm2 = M(1,2)*x1 + M(2,2)*x2 + M(3,2)*x3; 
    xm3 = M(1,3)*x1 + M(2,3)*x2 + M(3,3)*x3; 

    P_m1 = M(1,1)*(P1 + (x1-xm1)*(x1-xm1)') + M(2,1)*(P2 + (x2-xm1)*(x2-xm1)') + M(3,1)*(P3 + (x3-xm1)*(x3-xm1)'); 
    P_m2 = M(1,2)*(P1 + (x1-xm2)*(x1-xm2)') + M(2,2)*(P2 + (x2-xm2)*(x2-xm2)') + M(3,2)*(P3 + (x3-xm2)*(x3-xm2)'); 
    P_m3 = M(1,3)*(P1 + (x1-xm3)*(x1-xm3)') + M(2,3)*(P2 + (x2-xm3)*(x2-xm3)') + M(3,3)*(P3 + (x3-xm3)*(x3-xm3)'); 

    % --- MODEL 1: CV UPDATE ---
    xp1 = A1*xm1; Pp1 = A1*P_m1*A1' + Q1;
    z1 = y - C*xp1; S1 = C*Pp1*C' + R; K1 = Pp1*C'/S1;
    x1 = xp1 + K1*z1; P1 = (eye(7) - K1*C)*Pp1;
    
    % --- MODEL 2: CA UPDATE ---
    xp2 = A2*xm2; Pp2 = A2*P_m2*A2' + Q2;
    z2 = y - C*xp2; S2 = C*Pp2*C' + R; K2 = Pp2*C'/S2;
    x2 = xp2 + K2*z2; P2 = (eye(7) - K2*C)*Pp2;

    % --- MODEL 3: EKF (CARTESIAN CTRV) UPDATE ---
    pos_x = xm3(1); pos_y = xm3(2); vx = xm3(3); vy = xm3(4); w = xm3(7);
    
    if abs(w) > 1e-4
        sw = sin(w*dt); cw = cos(w*dt); w2 = w^2;
        % Non-linear prediction using Cartesian velocities
        x_pred = pos_x + (vx/w)*sw - (vy/w)*(1-cw);
        y_pred = pos_y + (vx/w)*(1-cw) + (vy/w)*sw;
        vx_pred = vx*cw - vy*sw;
        vy_pred = vx*sw + vy*cw;
        
        % The Cartesian Jacobian Matrix (F)
        F3 = eye(7);
        F3(1,3) = sw/w;         F3(1,4) = -(1-cw)/w;
        F3(2,3) = (1-cw)/w;     F3(2,4) = sw/w;
        F3(3,3) = cw;           F3(3,4) = -sw;
        F3(4,3) = sw;           F3(4,4) = cw;
        
        F3(1,7) = (vx*(w*dt*cw - sw) - vy*(w*dt*sw - (1-cw))) / w2;
        F3(2,7) = (vx*(w*dt*sw - (1-cw)) + vy*(w*dt*cw - sw)) / w2;
        F3(3,7) = -dt*(vx*sw + vy*cw);
        F3(4,7) = dt*(vx*cw - vy*sw);
        
        F3(5,5) = 0; F3(6,6) = 0; % Kill ax, ay
    else
        % Linear fallback if turn rate is near zero
        x_pred = pos_x + vx*dt; y_pred = pos_y + vy*dt;
        vx_pred = vx; vy_pred = vy;
        F3 = eye(7); F3(1,3) = dt; F3(2,4) = dt; F3(5,5) = 0; F3(6,6) = 0;
    end
    
    xp3 = [x_pred; y_pred; vx_pred; vy_pred; 0; 0; w];
    Pp3 = F3*P_m3*F3' + Q3;
    z3 = y - C*xp3; S3 = C*Pp3*C' + R; K3 = Pp3*C'/S3;
    x3 = xp3 + K3*z3; P3 = (eye(7) - K3*C)*Pp3;
    
    % --- LIKELIHOOD & UPDATE ---
    logL1 = -0.5*(log(det(2*pi*S1)) + z1'*(S1\z1)); 
    logL2 = -0.5*(log(det(2*pi*S2)) + z2'*(S2\z2)); 
    logL3 = -0.5*(log(det(2*pi*S3)) + z3'*(S3\z3)); 

    logL1 = max(logL1, -600);
    logL2 = max(logL2, -600);
    logL3 = max(logL3, -600);
    
    % Filter out disabled models mathematically
    if ~active_models(1), logL1 = -inf; end
    if ~active_models(2), logL2 = -inf; end
    if ~active_models(3), logL3 = -inf; end
    
    maxLog = max([logL1 logL2 logL3]); 
    L = [exp(logL1 - maxLog); exp(logL2 - maxLog); exp(logL3 - maxLog)];
    
    cpm = L.*(TPM'*cpm); 
    cpm = cpm/sum(cpm); 
    
    x_est(:,k) = cpm(1)*x1 + cpm(2)*x2 + cpm(3)*x3;
    prob_history(:,k) = cpm;
end

%% 4. VISUALIZATION
err = sqrt((data_true.x - x_est(1,:)).^2 + (data_true.y - x_est(2,:)).^2);

figure('Name', 'Missile Defense Arena', 'Position', [100, 100, 1200, 500]);
subplot(1,2,1);
plot(data_true.x, data_true.y, 'k-', 'LineWidth', 2); hold on;
plot(measurements(1,1:10:end), measurements(2,1:10:end), 'r.', 'MarkerSize', 4); % Decimated noise for visual clarity
plot(x_est(1,:), x_est(2,:), 'b-', 'LineWidth', 1.5);
legend('True Flight Path', 'Radar Blips', 'Hybrid Track');
title('60s Multi-Phase Missile Track'); axis equal; grid on;

subplot(1,2,2);
plot(data_true.t, err, 'b', 'LineWidth', 1.5);
title('Tracking Error Profile'); xlabel('Time (s)'); ylabel('Error (m)'); grid on;

figure('Name', 'IMM Brain (Active Models Only)');
colors = {'b', 'r', 'm'}; labels = {'CV Model', 'CA Model', 'EKF (CTRV) Model'};
hold on;
for i = 1:3
    if active_models(i)
        plot(data_true.t, prob_history(i,:), colors{i}, 'LineWidth', 2, 'DisplayName', labels{i});
    end
end
legend('show'); title('Model Activation During Flight Phases'); xlabel('Time (s)'); grid on;
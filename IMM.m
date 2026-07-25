clc; 
clear; 
close all;

% state space will be 
% x(n+1) = Ax(n) + Bu(n), we have no idea about u(n) so we model based on
% gaussian noise of known standard deviation 
% y(n) = Cx(n) + gaussian noise of q_meas standard deviation

%% 1. Setup Data (Your squiggles)

dt = 1e-2;
data_true = drawTrajectory();
data_true.t = data_true.t(8:end);
data_true.x = data_true.x(8:end);
data_true.y = data_true.y(8:end);
data_true = resampleTrajectory(data_true, dt);

len = length(data_true.t);

q_meas = 0.02;
measurements = [data_true.x; data_true.y] + q_meas*randn(2, len); 

%% 2. Model Definitions

% State inputs are x(n) as vertical(x y vx vy ax ay), u(n) as vertical(ax,
% ay) as ideally constant velocity, implying that the state experiences small random acceleration ideally speaking

% Model 1: Constant Velocity (CV)
A1 = [1 0 dt 0 0 0; 
      0 1 0 dt 0 0; 
      0 0 1 0 0 0; 
      0 0 0 1 0 0; 
      0 0 0 0 0 0; 
      0 0 0 0 0 0];

B1 = [0.5*dt^2 0; 
      0 0.5*dt^2; 
      dt 0; 
      0 dt; 
      1 0; 
      0 1];

q_1 = 0.02; % small because lower order
Q1 = B1 * (q_1^2 * eye(2)) * B1';

% Model 2: Constant Acceleration (CA)
A2 = [1 0 dt 0 0.5*dt^2 0; 
      0 1 0 dt 0 0.5*dt^2; 
      0 0 1 0 dt 0; 
      0 0 0 1 0 dt; 
      0 0 0 0 1 0; 
      0 0 0 0 0 1];

B2 = [(1/6)*dt^3 0; 
      0 (1/6)*dt^3; 
      0.5*dt^2 0; 
      0 0.5*dt^2; 
      dt 0;
      0 dt];

q_2 = 0.04; % large because higher order
Q2 = B2 * (q_2^2 * eye(2)) * B2';

% Model 3: not decided yet, will do something later

C = [1 0 0 0 0 0; 
     0 1 0 0 0 0];

R = q_meas^2 * eye(2); % accounting for observer noise 

%% 3. IMM Parameters

% Transition Probability Matrix (TPM)
% High probability to stay in current model, but still decent probability
% of switching, system will be kind of skittish when uniform but very
% snappy when change is needed, switch to 0.95-0.05 if stability required 
TPM = [0.9, 0.1;  % CV -> [CV, CA]
       0.1, 0.9]; % CA -> [CV, CA]

cpm = [0.5; 
      0.5]; % CURRENT PROBABILITY of which MODEL I am following right now
            % (right now is n-1 step, I just read it and I will now predict the nth step)

x1 = [measurements(:,1); 
      0; 
      0; 
      0; 
      0]; % State for CV

x2 = [measurements(:,1); 
      0; 
      0; 
      0; 
      0]; % State for CA

P1 = diag([1 1 10 10 100 100]);
P2 = P1;

% Storage
x_est = zeros(6, len);
prob_history = zeros(2, len);

%% 4. The IMM Loop

for k = 2:len
    y = measurements(:,k);
    
    % --- Step A: Mixing (Interaction) ---

    % In a full IMM, states are mixed here based on TPM. 
    fpm = TPM'*cpm; % FUTURE PROBABILITY of which MODEL I will be in at the nth step 
                    % (I have still only observed the n-1 step till yet)

    % We will find the M matrix
    % if I assume that nth step will be operating on model number 1 or 2, then
    % is n-1 step operating on model 1 or model 2? 
    % Mij means is i, will be j
    M = zeros(2, 2);
    M(1,1) = TPM(1,1)*cpm(1)/fpm(1); % is m1, will be m1
    M(2,1) = TPM(2,1)*cpm(2)/fpm(1); % is m2, will be m1
    M(1,2) = TPM(1,2)*cpm(1)/fpm(2); % is m1, will be m2
    M(2,2) = TPM(2,2)*cpm(2)/fpm(2); % is m2, will be m2

    % mix the states 
    x_m1 = M(1,1)*x1 + M(2,1)*x2; % mixed state for model1, 
                                  % we give this to model1 under the assumption that nth state will certainly be model1
    x_m2 = M(1,2)*x1 + M(2,2)*x2; % mixed state for model2, same logic

    % mix the covariances too, similar logic
    d_11 = x1 - x_m1; % deviation that came from what model1 gave as n-1 and what we are giving model1 as n-1
    d_21 = x2 - x_m1; % similar for model2 to model1
    P_m1 = M(1,1)*(P1 + d_11*d_11') + M(2,1)*(P2 + d_21*d_21'); % interpolate covariances, add more cause none of them 
                                                               % gave the right answer so incentivise them to try harder

    d_12 = x1 - x_m2; % same logic reversed
    d_22 = x2 - x_m2; % yap yap
    P_m2 = M(1,2)*(P1 + d_12*d_12') + M(2,2)*(P2 + d_22*d_22'); 


    % --- Step B: Filter Updates ---
    % Filter 1 (CV)
    x_p1 = A1*x_m1;
    P_p1 = A1*P_m1*A1' + Q1;
    z1 = y - C*x_p1;
    S1 = C*P_p1*C' + R;
    K1 = P_p1*C'/S1;
    x1 = x_p1 + K1*z1;
    P1 = (eye(6) - K1*C)*P_p1;
    
    % Filter 2 (CA)
    x_p2 = A2*x_m2;
    P_p2 = A2*P_m2*A2' + Q2;
    z2 = y - C*x_p2;
    S2 = C*P_p2*C' + R;
    K2 = P_p2*C'/S2;
    x2 = x_p2 + K2*z2;
    P2 = (eye(6) - K2*C)*P_p2;
    
    % --- Step C: Weighting (Likelihood) ---
    % Calculate how well each model fits the measurement
    % Calculate the log-likelihoods
    logL1 = -0.5*(log(det(2*pi*S1)) + z1'*(S1\z1));
    logL2 = -0.5*(log(det(2*pi*S2)) + z2'*(S2\z2));
    
    % Apply a "Log-Floor"
    % This prevents a model from becoming so unlikely that it can't recover
    logL1 = max(logL1, -600); % keeping lowest model probability relatively high, can drop both to -700 for stability
    logL2 = max(logL2, -600);
    
    % 3. The "Max-Subtraction" Trick (Crucial for Stability)
    % This ensures that at least one model has an exp() input of 0, so L_safe = 1
    maxLog = max(logL1, logL2);
    L1 = exp(logL1 - maxLog); 
    L2 = exp(logL2 - maxLog);
    
    % 4. Update probabilities
    cpm = [L1;L2].*(TPM'*cpm);
    cpm = cpm/sum(cpm); % Normalize
    
    % --- Step D: Combined State ---
    x_est(:,k) = cpm(1)*x1 + cpm(2)*x2;
    prob_history(:,k) = cpm;
end

%% 5. Visualization

figure('Name', 'IMM Tracking Results');
plot(measurements(1,:), measurements(2,:), 'r-'); hold on;
plot(x_est(1,:), x_est(2,:), 'g-');
legend('Noisy Measurement', 'IMM Combined Estimate');
title('Trackpad Squiggle Tracking'); axis equal; grid on;

figure('Name', 'Model Probabilities');
subplot(2,1,1)
plot(data_true.t, prob_history(1,:), 'b');
ylabel('Prob(CV)'); grid on; title('Model Probabilities Over Time');
subplot(2,1,2)
plot(data_true.t, prob_history(2,:), 'r');
ylabel('Prob(CA)'); xlabel('Time (s)'); grid on;
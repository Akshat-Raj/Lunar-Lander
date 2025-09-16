// This function is the AI's "brain".
// It takes the lander's current state and returns which controls to activate.
export function getBotInput(lander, landingPad) {
  const action = {
    thrust: false,
    rotate: 'none', // 'left', 'right', or 'none'
  };

  // --- AI Decision Logic ---

  // Calculate distances and errors
  const targetX = landingPad.center;
  const errorX = lander.x - targetX;
  const errorAngle = lander.angle;
  const errorVx = lander.vx;
  const errorVy = lander.vy;
  const distanceToGround = 550 - lander.y;

  // --- Priority 1: Final approach and landing ---
  // If we are close to the pad and moving slowly, focus only on staying upright and landing gently.
  if (Math.abs(errorX) < 20 && distanceToGround < 100) {
    // Kill horizontal velocity
    if (errorVx > 0.2) {
      action.rotate = 'right';
    } else if (errorVx < -0.2) {
      action.rotate = 'left';
    } else {
      action.rotate = 'none';
    }

    // Keep the angle straight
    if (errorAngle > 0.05) {
      action.rotate = 'left';
    } else if (errorAngle < -0.05) {
      action.rotate = 'right';
    }

    // Slow down for a soft landing
    if (errorVy > 1.0) {
      action.thrust = true;
    }

    return action;
  }

  // --- Priority 2: Horizontal alignment ---
  // The main goal is to reduce the horizontal error (errorX) and horizontal velocity (errorVx).
  // This is a PID-like controller: it looks at the error and its rate of change.
  const targetAngle = -errorX * 0.05 - errorVx * 0.5;

  // Rotate towards the target angle
  if (errorAngle < targetAngle - 0.1) {
    action.rotate = 'right';
  } else if (errorAngle > targetAngle + 0.1) {
    action.rotate = 'left';
  } else {
    action.rotate = 'none';
  }

  // --- Priority 3: Vertical speed control ---
  // If we are tilted too much, don't use the main thruster.
  if (Math.abs(errorAngle) < 0.4) {
    // If we are falling too fast OR moving up too slowly, fire main thruster.
    if (errorVy > 1.5 || (distanceToGround < 300 && errorVy > 0.5)) {
      action.thrust = true;
    }
  }

  return action;
}
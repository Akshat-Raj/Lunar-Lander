import React, { useState, useRef, useEffect, useCallback } from 'react';
import './App.css';

// ... App and HUD components are unchanged
function App() {
  const [gameStatus, setGameStatus] = useState('start');
  const [fuel, setFuel] = useState(500);
  const [score, setScore] = useState(0);
  const [gameMode, setGameMode] = useState('player'); // 'player', 'bot_visual', 'bot_training'

  const startGame = () => {
    setFuel(500);
    setScore(0);
    setGameStatus('playing');
  };

  const cycleGameMode = () => {
    setGameMode(currentMode => {
      if (currentMode === 'player') return 'bot_visual';
      if (currentMode === 'bot_visual') return 'bot_training';
      return 'player'; // Cycle back to player
    });
  };

  const getNextModeText = () => {
    if (gameMode === 'player') return 'Bot (Visual)';
    if (gameMode === 'bot_visual') return 'Bot (Training)';
    return 'Player';
  };

  return (
    <div className="app-container">
      <h1>Lunar Lander</h1>
      <HUD fuel={fuel} score={score} status={gameStatus} mode={gameMode} />
      <GameCanvas
        gameStatus={gameStatus}
        setGameStatus={setGameStatus}
        setFuel={setFuel}
        setScore={setScore}
        gameMode={gameMode}
      />
      {gameStatus !== 'playing' && (
        <div className="game-overlay">
          <h2>
            {gameStatus === 'won' ? `Mission Accomplished! Score: ${Math.round(score)}` : gameStatus === 'lost' ? 'Mission Failed!' : 'Awaiting Orders'}
          </h2>
          <button onClick={startGame}>
            {gameStatus === 'start' ? 'Start Mission' : 'Play Again'}
          </button>
        </div>
      )}
      <div className="controls">
        <button onClick={cycleGameMode}>
          Switch to {getNextModeText()} Mode
        </button>
      </div>
    </div>
  );
}

const HUD = ({ fuel, score, status, mode }) => {
  return (
    <div className="hud">
      <p>Fuel: {Math.round(fuel)}</p>
      <p>Score: {Math.round(score)}</p>
      <p>Mode: {mode.replace('_', ' ')}</p>
      <p>Status: <span className={status}>{status}</span></p>
    </div>
  );
};


// ==============
// Core Game Canvas Component (Definitive Version)
// ==============
const GameCanvas = ({ gameStatus, setGameStatus, setFuel, setScore, gameMode }) => {
  const canvasRef = useRef(null);
  const gameLoopRef = useRef();
  const landerRef = useRef({
    x: 400, y: 50, vx: 0, vy: 0, angle: 0,
    thrust: 0.1, rotateSpeed: 0.05, fuel: 500,
  });
  const landingPadRef = useRef({
    x: 350, y: 550, width: 100, center: 400,
  });
  const episodeScoreRef = useRef(0);
  const keysRef = useRef({});
  const socketRef = useRef(null);
  const actionResolverRef = useRef(null);
  const prevRewardRef = useRef(0);

  const GRAVITY = 0.015;
  const isBotMode = gameMode === 'bot_visual' || gameMode === 'bot_training';

  useEffect(() => {
    if (isBotMode) {
      if (!socketRef.current || socketRef.current.readyState === WebSocket.CLOSED) {
        
        const socketURL = gameMode === 'bot_training' ? 'ws://localhost:8765' : 'ws://localhost:8766';
        socketRef.current = new WebSocket(socketURL);
        
        console.log(`Connecting to ${socketURL}`);
        socketRef.current.onopen = () => console.log("Connected to Python backend.");
        
        socketRef.current.onmessage = (event) => {
          const message = JSON.parse(event.data);
          switch (message.type) {
            case 'new_episode':
              prevRewardRef.current = 0;
              setFuel(500);
              setGameStatus('playing');
              break;
            case 'action':
              if (actionResolverRef.current) { actionResolverRef.current(message); }
              break;
            default:
              console.log("Unknown message type:", message.type);
          }
        };
        socketRef.current.onerror = (error) => console.error("WebSocket Error:", error);
        socketRef.current.onclose = () => console.log("WebSocket disconnected.");
      }
    } else {
      if (socketRef.current) {
        socketRef.current.close();
        socketRef.current = null;
      }
    }
  }, [isBotMode, gameMode, setGameStatus, setFuel]);

  const handleKeyDown = useCallback((e) => { keysRef.current[e.key] = true; }, []);
  const handleKeyUp = useCallback((e) => { keysRef.current[e.key] = false; }, []);
  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
    };
  }, [handleKeyDown, handleKeyUp]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const lander = landerRef.current;
    const landingPad = landingPadRef.current;

    const update = async () => {
      if (gameStatus !== 'playing') return false;

      const prevState = { x: lander.x, y: lander.y, vx: lander.vx, vy: lander.vy, angle: lander.angle };
      let input = { thrust: false, rotate: 'none' };

      if (gameMode === 'player') {
        input = { thrust: keysRef.current['ArrowUp'], rotate: keysRef.current['ArrowLeft'] ? 'left' : (keysRef.current['ArrowRight'] ? 'right' : 'none') };
      } else if (isBotMode && socketRef.current?.readyState === WebSocket.OPEN) {
          const groundContact = (lander.y >= landingPad.y - 25) ? 1.0 : 0.0; 
          
          // --- KEY CHANGE: Feature-Engineered State Vector ---
          const state = [
            // Give the agent the direct distance to the target, not absolute positions
            (landingPad.center - lander.x) / (canvas.width / 2), // Normalized horizontal distance (-1 to 1)
            (landingPad.y - lander.y) / canvas.height, // Normalized vertical distance
            lander.vx / 2.0, // Normalize velocity to a smaller range
            lander.vy / 2.0,
            lander.angle,
            groundContact,
            // We no longer need to send the pad's absolute position
            lander.fuel / 500 // Tell the agent how much fuel it has
          ];
          
          socketRef.current.send(JSON.stringify({ type: 'state', state, reward: prevRewardRef.current }));

          const actionResponse = await new Promise(resolve => { actionResolverRef.current = resolve; });
          const action = actionResponse.action;
          input.thrust = (action === 1);
          input.rotate = (action === 2) ? 'left' : (action === 3) ? 'right' : 'none';
      }
      
      if (input.thrust && lander.fuel > 0) { lander.vx += Math.sin(lander.angle) * lander.thrust; lander.vy -= Math.cos(lander.angle) * lander.thrust; lander.fuel -= 1; setFuel(f => f - 1); }
      if (input.rotate === 'left' && lander.fuel > 0) { lander.angle -= lander.rotateSpeed; lander.fuel -= 0.1; setFuel(f => f - 0.1); }
      if (input.rotate === 'right' && lander.fuel > 0) { lander.angle += lander.rotateSpeed; lander.fuel -= 0.1; setFuel(f => f - 0.1); }
      
      lander.vy += GRAVITY; lander.x += lander.vx; lander.y += lander.vy;
      
      let reward = 0;
      if (isBotMode) {
        // --- KEY CHANGE: Final Shaped Reward Function ---
        
        // 1. MAIN DRIVER: Reward getting closer to the pad.
        reward += (Math.abs(prevState.x - landingPad.center) - Math.abs(lander.x - landingPad.center));
        reward += (Math.abs(prevState.y - landingPad.y) - Math.abs(lander.y - landingPad.y));

        // 2. PENALTIES for being in a bad state.
        reward -= Math.abs(lander.angle) * 0.5;
        const speed = Math.sqrt(lander.vx * lander.vx + lander.vy * lander.vy);
        reward -= speed * 0.2;

        // 3. PRECISION BONUS for being in a good state.
        const isAbovePad = Math.abs(lander.x - landingPad.center) < (landingPad.width / 2);
        if (isAbovePad) {
          reward += 1.0;
        }

        // 4. EFFICIENCY PENALTY
        if (input.thrust) reward -= 0.1;
        
        episodeScoreRef.current += reward;
        setScore(episodeScoreRef.current);
      }
      
      prevRewardRef.current = reward;

      const isTouchingGround = lander.y >= landingPad.y - 25;
      const isOutOfBounds = lander.x < 0 || lander.x > canvas.width || lander.y < 0;
      const isGameOver = isOutOfBounds || (isTouchingGround && lander.y < canvas.height - 50) || lander.fuel <= 0;

      if (isGameOver) {
          const isWithinPad = lander.x > landingPad.x && lander.x < landingPad.x + landingPad.width;
          const isSafeSpeed = lander.vy < 1.5 && Math.abs(lander.vx) < 1.5;
          const isUpright = Math.abs(lander.angle) < 0.1;
          
          let finalStepReward = prevRewardRef.current;
          if (isTouchingGround && isWithinPad && isSafeSpeed && isUpright) {
            setGameStatus('won');
            finalStepReward += 300;
          } else {
            setGameStatus('lost');
            finalStepReward -= 100;
          }

          if (isBotMode && socketRef.current?.readyState === WebSocket.OPEN) {
             socketRef.current.send(JSON.stringify({ type: 'game_over', reward: finalStepReward }));
          }
          return true;
      }
      return false;
    };
    
    // ... draw() logic is unchanged ...
    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = 'grey';
      ctx.fillRect(0, canvas.height - 50, canvas.width, 50);
      ctx.fillStyle = 'green';
      ctx.fillRect(landingPad.x, landingPad.y, landingPad.width, 10);
      ctx.save();
      ctx.translate(lander.x, lander.y);
      ctx.rotate(lander.angle);
      let currentKeys = keysRef.current;
      if (isBotMode) { currentKeys = {}; }
      if (currentKeys['ArrowUp'] && lander.fuel > 0) {
        ctx.fillStyle = 'orange'; ctx.beginPath(); ctx.moveTo(0, 20); ctx.lineTo(7, 25 + Math.random() * 10); ctx.lineTo(-7, 25 + Math.random() * 10); ctx.closePath(); ctx.fill();
      }
      if (currentKeys['ArrowLeft'] && lander.fuel > 0) {
        ctx.fillStyle = 'orange'; ctx.beginPath(); ctx.moveTo(15, 5); ctx.lineTo(20 + Math.random() * 5, 5); ctx.lineTo(15, 10); ctx.closePath(); ctx.fill();
      }
      if (currentKeys['ArrowRight'] && lander.fuel > 0) {
        ctx.fillStyle = 'orange'; ctx.beginPath(); ctx.moveTo(-15, 5); ctx.lineTo(-20 - Math.random() * 5, 5); ctx.lineTo(-15, 10); ctx.closePath(); ctx.fill();
      }
      ctx.fillStyle = '#cccccc'; ctx.strokeStyle = '#999999'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, -18); ctx.lineTo(15, 5); ctx.lineTo(10, 15); ctx.lineTo(-10, 15); ctx.lineTo(-15, 5); ctx.closePath(); ctx.fill(); ctx.stroke();
      ctx.fillStyle = '#77aaff'; ctx.beginPath(); ctx.arc(0, -8, 5, 0, 2 * Math.PI); ctx.fill();
      ctx.strokeStyle = '#cccccc'; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(-10, 15); ctx.lineTo(-20, 25); ctx.moveTo(10, 15); ctx.lineTo(20, 25); ctx.stroke();
      ctx.restore();
    };

    if (gameStatus === 'playing') {
        episodeScoreRef.current = 0;

        const newPadX = Math.random() * (canvas.width - landingPadRef.current.width);
        landingPadRef.current = {
            ...landingPadRef.current,
            x: newPadX,
            center: newPadX + (landingPadRef.current.width / 2),
        };

        landerRef.current = {
            ...landerRef.current,
            x: canvas.width / 2, y: 50,
            // --- We are now solving the full problem ---
            vx: (Math.random() - 0.5) * 2, 
            vy: 0,
            angle: 0, fuel: 500,
        };
        
        if (gameMode === 'bot_training') {
            const runTurboEpisode = async () => {
                let isEpisodeOver = false;
                while (!isEpisodeOver) {
                    isEpisodeOver = await update();
                }
            };
            runTurboEpisode();
        } else {
            const mainLoop = () => {
                update().then((isGameOver) => {
                    draw();
                    if (!isGameOver) {
                        gameLoopRef.current = requestAnimationFrame(mainLoop);
                    }
                });
            };
            mainLoop();
        }
    }
    
    return () => { cancelAnimationFrame(gameLoopRef.current); };

  }, [gameStatus, setGameStatus, setFuel, setScore, gameMode, isBotMode, handleKeyDown, handleKeyUp]);

  return <canvas ref={canvasRef} width={800} height={600} />;
};

export default App;
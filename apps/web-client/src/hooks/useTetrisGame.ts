"use client";

import { useState, useEffect, useCallback, useRef, useMemo } from "react";
import {
  createEmptyGrid,
  getRandomPiece,
  checkCollision,
  rotateMatrix,
  mergePieceToGrid,
  clearLines,
  calculateScore,
  BOARD_WIDTH,
  BOARD_TOTAL_HEIGHT,
  BOARD_BUFFER_HEIGHT,
  Piece,
  PieceType,
  TETROMINOES,
  placementActionFromPiece,
} from "../lib/tetris";

const DEMONSTRATION_STORAGE_KEY = "tetris-rl-demonstrations-v1";
const MAX_STORED_DEMONSTRATIONS = 10_000;

interface DemonstrationSample {
  grid: number[][];
  currentPiece: Piece;
  nextPiece: Piece;
  rotation: number;
  column: number;
}

function canonicalPiece(type: PieceType): Piece {
  const shape = TETROMINOES[type].shape.map((row) => [...row]);
  return {
    type,
    shape,
    x: Math.floor((BOARD_WIDTH - shape[0].length) / 2),
    y: 0,
  };
}

export function useTetrisGame() {
  const [grid, setGrid] = useState<number[][]>(createEmptyGrid());
  const [currentPiece, setCurrentPiece] = useState<Piece | null>(null);
  const [nextPiece, setNextPiece] = useState<Piece | null>(null);
  const nextPieceRef = useRef<Piece | null>(null);

  const [score, setScore] = useState<number>(0);
  const [lines, setLines] = useState<number>(0);
  const [gameOver, setGameOver] = useState<boolean>(false);
  const [gameStarted, setGameStarted] = useState<boolean>(false);
  const [isPaused, setIsPaused] = useState<boolean>(false);
  const [mode, setMode] = useState<"user" | "ai">("user");
  const [tickRate, setTickRate] = useState<number>(500);
  const [demonstrationCount, setDemonstrationCount] = useState(0);
  const demonstrationsRef = useRef<DemonstrationSample[]>([]);

  const gridRef = useRef(grid);
  gridRef.current = grid;
  const currentPieceRef = useRef(currentPiece);
  currentPieceRef.current = currentPiece;
  const gameOverRef = useRef(gameOver);
  gameOverRef.current = gameOver;
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const scoreRef = useRef(score);
  scoreRef.current = score;
  const aiStepInFlightRef = useRef(false);

  const backendUrl =
    process.env.NEXT_PUBLIC_BACKEND_URL || "http://localhost:3001";

  useEffect(() => {
    try {
      const stored = JSON.parse(
        localStorage.getItem(DEMONSTRATION_STORAGE_KEY) || "[]",
      );
      if (Array.isArray(stored)) {
        demonstrationsRef.current = stored;
        setDemonstrationCount(stored.length);
      }
    } catch {
      localStorage.removeItem(DEMONSTRATION_STORAGE_KEY);
    }
  }, []);

  const recordPlacement = useCallback((piece: Piece, board: number[][]) => {
    const next = nextPieceRef.current;
    if (modeRef.current !== "user" || !next) return;
    const action = placementActionFromPiece(piece);
    const sample: DemonstrationSample = {
      grid: board.map((row) => [...row]),
      currentPiece: canonicalPiece(piece.type),
      nextPiece: canonicalPiece(next.type),
      rotation: action.rotation,
      column: action.column,
    };
    const samples = [...demonstrationsRef.current, sample].slice(
      -MAX_STORED_DEMONSTRATIONS,
    );
    demonstrationsRef.current = samples;
    setDemonstrationCount(samples.length);
    try {
      localStorage.setItem(DEMONSTRATION_STORAGE_KEY, JSON.stringify(samples));
    } catch {
      // A full/disabled localStorage should not interrupt the game.
    }
  }, []);

  const downloadDemonstrations = useCallback(() => {
    const blob = new Blob(
      [
        JSON.stringify(
          {
            version: 1,
            exportedAt: new Date().toISOString(),
            samples: demonstrationsRef.current,
          },
          null,
          2,
        ),
      ],
      { type: "application/json" },
    );
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "tetris-demonstrations.json";
    link.click();
    URL.revokeObjectURL(url);
  }, []);

  const clearDemonstrations = useCallback(() => {
    demonstrationsRef.current = [];
    setDemonstrationCount(0);
    localStorage.removeItem(DEMONSTRATION_STORAGE_KEY);
  }, []);

  const spawnPiece = useCallback((currentGrid: number[][]): boolean => {
    const newPiece = nextPieceRef.current || getRandomPiece();
    const upcomingPiece = getRandomPiece();
    nextPieceRef.current = upcomingPiece;
    setNextPiece(upcomingPiece);

    if (checkCollision(currentGrid, newPiece, 0, 0)) {
      setGameOver(true);
      return false;
    }
    setCurrentPiece(newPiece);
    return true;
  }, []);

  const startGame = () => {
    const emptyGrid = createEmptyGrid();
    setGrid(emptyGrid);
    setScore(0);
    setLines(0);
    setGameOver(false);
    setIsPaused(false);
    setGameStarted(true);
    nextPieceRef.current = getRandomPiece();
    spawnPiece(emptyGrid);

    setTimeout(() => {
      document.getElementById("start-restart-button")?.blur();
    }, 100);
  };

  const togglePause = () => {
    setIsPaused((prev) => !prev);
    setTimeout(() => {
      document.getElementById("pause-resume-button")?.blur();
    }, 10);
  };

  const movePiece = useCallback((dx: number, dy: number): boolean => {
    if (!currentPieceRef.current || gameOverRef.current) return false;
    if (!checkCollision(gridRef.current, currentPieceRef.current, dx, dy)) {
      setCurrentPiece((prev) =>
        prev ? { ...prev, x: prev.x + dx, y: prev.y + dy } : null,
      );
      return true;
    }
    return false;
  }, []);

  const rotatePiece = useCallback(() => {
    if (!currentPieceRef.current || gameOverRef.current) return;
    const rotatedShape = rotateMatrix(currentPieceRef.current.shape);
    if (
      !checkCollision(
        gridRef.current,
        currentPieceRef.current,
        0,
        0,
        rotatedShape,
      )
    ) {
      setCurrentPiece((prev) =>
        prev ? { ...prev, shape: rotatedShape } : null,
      );
    }
  }, []);

  const lockPieceAndSpawnNext = useCallback(() => {
    if (!currentPieceRef.current) return;
    recordPlacement(currentPieceRef.current, gridRef.current);
    const merged = mergePieceToGrid(gridRef.current, currentPieceRef.current);
    const { newGrid, linesCleared } = clearLines(merged);

    setGrid(newGrid);
    if (linesCleared > 0) {
      setLines((prev) => prev + linesCleared);
      setScore((prev) => prev + calculateScore(linesCleared));
    }

    spawnPiece(newGrid);
  }, [recordPlacement, spawnPiece]);

  const dropPiece = useCallback(() => {
    if (!currentPieceRef.current || gameOverRef.current) return;
    if (!movePiece(0, 1)) {
      lockPieceAndSpawnNext();
    }
  }, [movePiece, lockPieceAndSpawnNext]);

  const hardDrop = useCallback(() => {
    if (!currentPieceRef.current || gameOverRef.current) return;
    let dy = 0;
    while (
      !checkCollision(gridRef.current, currentPieceRef.current, 0, dy + 1)
    ) {
      dy++;
    }
    const droppedPiece = {
      ...currentPieceRef.current,
      y: currentPieceRef.current.y + dy,
    };
    recordPlacement(droppedPiece, gridRef.current);
    const merged = mergePieceToGrid(gridRef.current, droppedPiece);
    const { newGrid, linesCleared } = clearLines(merged);
    setGrid(newGrid);
    if (linesCleared > 0) {
      setLines((prev) => prev + linesCleared);
      setScore((prev) => prev + calculateScore(linesCleared));
    }
    spawnPiece(newGrid);
  }, [recordPlacement, spawnPiece]);

  // Keyboard input listener
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (
        ["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", " "].includes(e.key)
      ) {
        e.preventDefault();
      }

      if (!gameStarted || gameOver || isPaused || mode !== "user") return;

      switch (e.key) {
        case "ArrowLeft":
        case "a":
        case "A":
          movePiece(-1, 0);
          break;
        case "ArrowRight":
        case "d":
        case "D":
          movePiece(1, 0);
          break;
        case "ArrowDown":
        case "s":
        case "S":
          dropPiece();
          break;
        case "ArrowUp":
        case "w":
        case "W":
          rotatePiece();
          break;
        case " ":
          hardDrop();
          break;
      }
    };

    window.addEventListener("keydown", handleKeyDown, { passive: false });
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [
    gameStarted,
    gameOver,
    isPaused,
    mode,
    movePiece,
    dropPiece,
    rotatePiece,
    hardDrop,
  ]);

  // AI Step function
  const executeAiStep = useCallback(async () => {
    if (
      !gameStarted ||
      gameOverRef.current ||
      isPaused ||
      modeRef.current !== "ai" ||
      aiStepInFlightRef.current
    )
      return;

    const pieceAtRequest = currentPieceRef.current;
    if (!pieceAtRequest) return;

    aiStepInFlightRef.current = true;

    try {
      const payload = {
        grid: gridRef.current,
        currentPiece: pieceAtRequest,
        nextPiece: nextPieceRef.current,
        score: scoreRef.current,
        gameOver: gameOverRef.current,
      };

      const response = await fetch(`${backendUrl}/api/game/step`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      // if (response.ok) {
      //   const data = await response.json();
      //   switch (data.action) {
      //     case "left":
      //       movePiece(-1, 0);
      //       break;
      //     case "right":
      //       movePiece(1, 0);
      //       break;
      //     case "rotate":
      //       rotatePiece();
      //       break;
      //     case "drop":
      //       dropPiece();
      //       break;
      //     default:
      //       dropPiece();
      //       break;
      //   }
      // } else {
      //   dropPiece();
      // }

      if (!response.ok) {
        dropPiece();
        return;
      }

      const data = await response.json();
      if (
        data.action !== "drop" ||
        !Number.isInteger(data.rotation) ||
        !Number.isInteger(data.column)
      ) {
        dropPiece();
        return;
      }

      const rotation = ((data.rotation % 4) + 4) % 4;
      const column = data.column;

      // Rotate the shape matrix
      if (currentPieceRef.current !== pieceAtRequest) {
        return;
      }

      let targetShape: number[][] = pieceAtRequest.shape;
      for (let i = 0; i < rotation; i++) {
        targetShape = rotateMatrix(targetShape);
      }

      const snappedPiece: Piece = {
        ...pieceAtRequest,
        shape: targetShape,
        x: column,
      };

      if (checkCollision(gridRef.current, snappedPiece, 0, 0)) {
        setGameOver(true);
        return;
      }

      // Find where to place the snapped piece on the grid before dropping it
      let dy = 0;

      while (!checkCollision(gridRef.current, snappedPiece, 0, dy + 1)) {
        dy++;
      }

      const droppedPiece: Piece = {
        ...snappedPiece,
        y: snappedPiece.y + dy,
      };

      // Merge the dropped piece into the grid and clear any completed lines
      const merged = mergePieceToGrid(gridRef.current, droppedPiece);
      const { newGrid, linesCleared } = clearLines(merged);

      setGrid(newGrid);

      if (linesCleared > 0) {
        setLines((prev) => prev + linesCleared);
        setScore((prev) => prev + calculateScore(linesCleared));
      }

      spawnPiece(newGrid);
    } catch (err) {
      dropPiece();
    } finally {
      aiStepInFlightRef.current = false;
    }
  }, [backendUrl, gameStarted, isPaused, movePiece, rotatePiece, dropPiece]);

  // Game loop interval
  useEffect(() => {
    if (!gameStarted || gameOver || isPaused) return;

    const interval = setInterval(() => {
      if (mode === "user") {
        dropPiece();
      } else {
        executeAiStep();
      }
    }, tickRate);

    return () => clearInterval(interval);
  }, [
    gameStarted,
    gameOver,
    isPaused,
    mode,
    tickRate,
    dropPiece,
    executeAiStep,
  ]);

  // Render combined grid
  const displayGrid = useMemo(() => {
    const rendered = grid.map((row) => [...row]);
    if (currentPiece) {
      for (let r = 0; r < currentPiece.shape.length; r++) {
        for (let c = 0; c < currentPiece.shape[r].length; c++) {
          if (currentPiece.shape[r][c] !== 0) {
            const targetX = currentPiece.x + c;
            const targetY = currentPiece.y + r;
            if (
              targetY >= 0 &&
              targetY < BOARD_TOTAL_HEIGHT &&
              targetX >= 0 &&
              targetX < BOARD_WIDTH
            ) {
              rendered[targetY][targetX] = currentPiece.shape[r][c];
            }
          }
        }
      }
    }
    return rendered.slice(BOARD_BUFFER_HEIGHT);
  }, [grid, currentPiece]);

  return {
    grid,
    currentPiece,
    nextPiece,
    score,
    lines,
    gameOver,
    gameStarted,
    isPaused,
    mode,
    setMode,
    tickRate,
    setTickRate,
    startGame,
    togglePause,
    demonstrationCount,
    downloadDemonstrations,
    clearDemonstrations,
    displayGrid,
  };
}

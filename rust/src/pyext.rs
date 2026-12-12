//! The Python bindings: `_rust`, a thin wrapper over `board` and `search`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::board::{self, NAMES};
use crate::search::{expectimax, nneonneo, ntuple};

fn pack(values: &[u32]) -> PyResult<u64> {
    board::pack(values).map_err(PyValueError::new_err)
}

fn direction_index(name: &str) -> PyResult<usize> {
    NAMES
        .iter()
        .position(|known| *known == name)
        .ok_or_else(|| PyValueError::new_err(format!("{name} is not a direction")))
}

/// nneonneo's search, as the Python side drives it.
#[pyclass]
struct Nneonneo {
    inner: nneonneo::Nneonneo,
}

#[pymethods]
impl Nneonneo {
    #[new]
    #[pyo3(signature = (depth=None))]
    fn new(depth: Option<u8>) -> PyResult<Self> {
        let inner = nneonneo::Nneonneo::new(depth).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// The best direction for `values`, or None when no slide changes the board.
    fn choose(&mut self, values: Vec<u32>) -> PyResult<Option<&'static str>> {
        let board = pack(&values)?;
        Ok(self.inner.choose(board).map(|direction| NAMES[direction]))
    }

    /// The board after one slide, as tiles.
    fn slide(&self, values: Vec<u32>, direction: &str) -> PyResult<Vec<u32>> {
        let board = pack(&values)?;
        let index = direction_index(direction)?;
        Ok(board::unpack(board::execute(index, board)))
    }

    /// What the search thinks of this board, without searching.
    fn heuristic(&self, values: Vec<u32>) -> PyResult<f32> {
        Ok(nneonneo::heuristic(pack(&values)?))
    }

    /// The game's score for the tiles on this board.
    fn score(&self, values: Vec<u32>) -> PyResult<f32> {
        Ok(nneonneo::score(pack(&values)?))
    }

    /// How many chance nodes the last `choose` expanded.
    #[getter]
    fn evaluated(&self) -> u64 {
        self.inner.evaluated()
    }
}

/// The hand-written search from `solver.py`, compiled.
#[pyclass]
struct Expectimax {
    inner: expectimax::Expectimax,
}

#[pymethods]
impl Expectimax {
    #[new]
    #[pyo3(signature = (depth=None, nodes=None))]
    fn new(depth: Option<u8>, nodes: Option<u32>) -> PyResult<Self> {
        let inner = expectimax::Expectimax::new(depth, nodes).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn choose(&mut self, values: Vec<u32>) -> PyResult<Option<&'static str>> {
        let board = pack(&values)?;
        Ok(self.inner.choose(board).map(|direction| NAMES[direction]))
    }

    /// The leaf's score for a board, for comparing against the Python search.
    fn heuristic(&self, values: Vec<u32>) -> PyResult<f64> {
        Ok(expectimax::leaf(pack(&values)?))
    }
}

/// The N-tuple search from `solver.py`, compiled: it owns the weights, so it
/// also learns from the moves the game really makes.
#[pyclass]
struct Ntuple {
    inner: ntuple::Ntuple,
}

#[pymethods]
impl Ntuple {
    #[new]
    #[pyo3(signature = (weights, depth=None, nodes=None))]
    fn new(weights: &str, depth: Option<u8>, nodes: Option<u32>) -> PyResult<Self> {
        let inner = ntuple::Ntuple::load(std::path::Path::new(weights), depth, nodes)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    fn choose(&mut self, values: Vec<u32>) -> PyResult<Option<&'static str>> {
        let board = pack(&values)?;
        Ok(self.inner.choose(board).map(|direction| NAMES[direction]))
    }

    /// The network's value for a board, for comparing against the Python search.
    fn value(&self, values: Vec<u32>) -> PyResult<f32> {
        Ok(self.inner.value(pack(&values)?))
    }

    /// One real move: the afterstate we chose, and the board it led to.
    fn observe(&mut self, after: Vec<u32>, seen: Vec<u32>) -> PyResult<()> {
        self.inner.observe(pack(&after)?, pack(&seen)?);
        Ok(())
    }

    /// Write the weights now.
    fn save(&self) -> PyResult<()> {
        self.inner.save().map_err(PyValueError::new_err)
    }

    #[getter]
    fn learned(&self) -> u64 {
        self.inner.learned()
    }
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Nneonneo>()?;
    m.add_class::<Expectimax>()?;
    m.add_class::<Ntuple>()?;
    Ok(())
}

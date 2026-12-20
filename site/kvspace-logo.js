const top = 30.6074
const middle = 156.9638
const joint = 283.3203
const bottom = 481.3926
const left = [48.273, 122.223]
const right = [396.302, 457.202]
const center = [219.025, 292.975]

function stroke([start, end], from, [targetStart, targetEnd], to) {
  return `M${start} ${from}H${end}L${targetEnd} ${to}H${targetStart}Z`
}

const stem = stroke(left, top, left, joint)
const upper = {
  k: stem + stroke(right, top, left, middle) + stroke(left, middle, right, joint),
  d: stem + stroke(left, top, right, middle) + stroke(right, middle, left, joint)
}
const lower = {
  v: stroke(left, joint, center, bottom) + stroke(right, joint, center, bottom),
  x: stroke(left, joint, right, bottom) + stroke(right, joint, left, bottom)
}

export function kvspaceLogo([first, second]) {
  if (!upper[first] || !lower[second]) throw new Error('Unknown logo ' + first + second)
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <rect width="512" height="512" fill="#D07E64"/>
  <path fill="#1D1A18" d="${upper[first]}"/>
  <path fill="#E4B3A4" d="${lower[second]}"/>
</svg>`
}

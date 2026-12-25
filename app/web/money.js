/* Sums of money in roubles, one rule for both pages. */

/* A sum in roubles, to the kopeck, as the locale writes it. What is above zero but under half
   a kopeck — the cost of a turn — is said to be less than a kopeck, not shown as nought. */
function rubles(amount) {
  const value = Number(amount);
  if (value > 0 && value < 0.005) return "менее 0,01 ₽";
  return `${value.toLocaleString("ru-RU", { maximumFractionDigits: 2 })} ₽`;
}

/* Денежные суммы в рублях, одно правило для обеих страниц. */

/* Сумма в рублях с точностью до копейки, как пишет локаль. Стоимость хода,
   которая выше нуля, но ниже полкопейки, пишется как «менее копейки», а не нулём. */
function rubles(amount) {
  const value = Number(amount);
  if (value > 0 && value < 0.005) return "менее 0,01 ₽";
  return `${value.toLocaleString("ru-RU", { maximumFractionDigits: 2 })} ₽`;
}

import unittest
from candidates import build


def line(text,x,y,w=220):
    return {"page":1,"view":"full","text":text,"box":[x,y,x+w,y+13],"conf":90,"block":1,"line":y}


class PrintedCandidates(unittest.TestCase):
    def test_roles_and_values(self):
        rows=[line("Fournisseur",30,30),line("Alpine Papier SA",30,49),
              line("Client",600,30),line("Acheteur AG",600,49),line("Rechnungsnummer: INV-0082",30,135),
              line("Date de facture: 15 janvier 2026",30,180),line("Échéance: 10.02.2026",30,240),
              line("Sous-total CHF 1’234.50",400,700),line("Total TTC CHF 1’330.20",400,742),
              line("Référence: 01234567890123456789",30,850)]
        result=build(rows)
        for key,val in {"issuer.name":"Alpine Papier SA","number":"INV-0082","issued_on":"2026-01-15","due_on":"2026-02-10","subtotal":1234.5,"total":1330.2,"currency":"CHF","payment.reference":"01234567890123456789"}.items():
            self.assertEqual(result[key][0]["value"],val,(key,result[key]))
            self.assertIn("box",result[key][0]["evidence"][-1])
        self.assertNotIn("Acheteur AG",[r["value"] for r in result["issuer.name"]])
    def test_blank_does_not_impute_totals(self):
        result=build([line("Sub-total",5,70),line("due: 2026-02-30",5,150)])
        self.assertEqual(result["subtotal"],[])
        self.assertEqual(result["total"],[])
        self.assertEqual(result["due_on"],[])
    def test_separate_views(self):
        title=line("Fornitore",20,40)
        stranger={**line("An unrelated heading",20,60),"view":"other","page":3}
        self.assertEqual(build([title,stranger])["issuer.name"],[])


if __name__=="__main__":
    unittest.main()
